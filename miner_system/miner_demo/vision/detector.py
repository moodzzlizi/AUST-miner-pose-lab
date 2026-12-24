from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Sequence
import numpy as np
import torch, torchvision

def _iou_and_containment(a, b):
    """IoU and containment of two xyxy boxes, used to remove nested duplicate persons."""
    x1=max(float(a[0]),float(b[0])); y1=max(float(a[1]),float(b[1])); x2=min(float(a[2]),float(b[2])); y2=min(float(a[3]),float(b[3]))
    inter=max(0.0,x2-x1)*max(0.0,y2-y1)
    aa=max(0.0,float(a[2])-float(a[0]))*max(0.0,float(a[3])-float(a[1])); bb=max(0.0,float(b[2])-float(b[0]))*max(0.0,float(b[3])-float(b[1]))
    iou=inter/(aa+bb-inter) if (aa+bb-inter)>1e-12 else 0.0
    cont=inter/min(aa,bb) if min(aa,bb)>1e-12 else 0.0
    return iou, cont

@dataclass
class Detection:
    bbox: tuple[float,float,float,float]  # original frame pixel xyxy
    score: float

class PersonDetector:
    """Frozen torchvision COCO person detector (switchable via YAML backend).

    The demo default is the full-resolution FasterRCNN-MobileNetV3-FPN. A 320px
    320px alternative is kept for comparison; on our 20-photo demo slice it found
    only 8/20 images at 0.30 versus 16/20 for the full-resolution model.
    """
    def __init__(self, cfg: dict, device: str = "cuda"):
        self.device=torch.device(device)
        self.score_threshold=float(cfg.get("score_threshold",.3))
        self.max_persons=int(cfg.get("max_persons",8))
        # The detector already applies its own NMS (IoU 0.5). These extra
        # deterministic suppression settings remove nested duplicate person boxes.
        self.nms_iou=float(cfg.get("nms_iou",0.30))
        self.containment=float(cfg.get("containment",0.80))
        backend=str(cfg.get("backend","torchvision_fasterrcnn_mobilenet_v3_large_fpn"))
        if "320" in backend:
            from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
            w=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
            self.model=fasterrcnn_mobilenet_v3_large_320_fpn(weights=w, box_score_thresh=min(0.05,self.score_threshold))
            self.model_name="torchvision/fasterrcnn_mobilenet_v3_large_320_fpn/COCO_V1"
        elif "fasterrcnn_mobilenet_v3_large_fpn" in backend:
            from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
            w=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            self.model=fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=min(0.05,self.score_threshold))
            self.model_name="torchvision/fasterrcnn_mobilenet_v3_large_fpn/COCO_V1"
        else:
            raise ValueError(f"Unsupported detector backend: {backend}")
        self.model.to(self.device).eval()
        # Optional resolution controls, kept as a tunable inference setting.
        if cfg.get("min_size") is not None:
            self.model.transform.min_size=(int(cfg["min_size"]),)
        if cfg.get("max_size") is not None:
            self.model.transform.max_size=int(cfg["max_size"])

    @torch.inference_mode()
    def detect(self,rgb: np.ndarray) -> list[Detection]:
        if rgb.dtype!=np.uint8: raise TypeError("image must be uint8 RGB")
        if rgb.ndim!=3 or rgb.shape[2]!=3: raise ValueError("image must be H,W,3 RGB")
        H,W=rgb.shape[:2]
        t=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float().div_(255.0).to(self.device)
        out=self.model([t])[0]
        boxes=out["boxes"].detach().cpu().numpy().astype(np.float32)
        scores=out["scores"].detach().cpu().numpy().astype(np.float32)
        labels=out["labels"].detach().cpu().numpy().astype(np.int64)
        rows=[]
        for b,s,l in zip(boxes,scores,labels):
            if int(l)!=1 or float(s)<self.score_threshold: continue
            x1,y1,x2,y2=map(float,b)
            x1=max(0.,min(x1,W-1.)); y1=max(0.,min(y1,H-1.)); x2=max(0.,min(x2,W)); y2=max(0.,min(y2,H))
            if x2-x1<2 or y2-y1<2: continue
            rows.append(Detection((x1,y1,x2,y2),float(s)))
        rows.sort(key=lambda d:-d.score)
        kept=[]
        for cand in rows:
            duplicate=False
            for k in kept:
                iou, cont=_iou_and_containment(cand.bbox,k.bbox)
                if iou>=self.nms_iou or cont>=self.containment:
                    duplicate=True; break
            if not duplicate: kept.append(cand)
        return kept[:self.max_persons]