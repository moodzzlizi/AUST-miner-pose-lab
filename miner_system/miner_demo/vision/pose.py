from __future__ import annotations
import numpy as np, torch
from .mmpose_bootstrap import bootstrap_mmpose

class PoseEstimator:
    """Official MMPose 1.3.2 RTMPose-M SimCC topdown estimator, CrowdPose-14."""
    def __init__(self,cfg: dict,device: str="cuda"):
        bootstrap_mmpose()
        from mmpose.apis import init_model, inference_topdown
        self.device=torch.device(device); self._inference_topdown=inference_topdown
        self.model=init_model(cfg["config"],None,device=str(self.device))
        ck=torch.load(cfg["checkpoint"],map_location="cpu",weights_only=False)
        state=ck["state_dict"] if isinstance(ck,dict) and "state_dict" in ck else ck
        missing,unexpected=self.model.load_state_dict(state,strict=True),None
        # strict=True raises; tuple-compatible assignment above is intentionally not unpacked.
        self.model.eval()
        self.model_name="mmpose/RTMPose-M-CrowdPose-256x192 (SimCC, 14 keypoints)"

    @torch.inference_mode()
    def estimate(self,image_bgr: np.ndarray,bboxes: np.ndarray|list) -> tuple[np.ndarray,np.ndarray]:
        bbs=np.asarray(bboxes,dtype=np.float32).reshape(-1,4)
        N=len(bbs)
        if N==0: return np.zeros((0,14,2),np.float32),np.zeros((0,14),np.float32)
        rs=self._inference_topdown(self.model,image_bgr,bboxes=bbs,bbox_format="xyxy")
        if len(rs)!=N: raise RuntimeError(f"topdown results {len(rs)} != bboxes {N}")
        kps=[]; scs=[]
        for i,r in enumerate(rs):
            p=r.pred_instances
            k=np.asarray(p.keypoints,dtype=np.float32).reshape(-1,14,2)
            s=np.asarray(p.keypoint_scores,dtype=np.float32).reshape(-1,14)
            if k.shape[0]!=1: raise RuntimeError(f"expected one person per topdown crop, got {k.shape}")
            kps.append(k[0]); scs.append(s[0])
        return np.stack(kps).astype(np.float32),np.stack(scs).astype(np.float32)
