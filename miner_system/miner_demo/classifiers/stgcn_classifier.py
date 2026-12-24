from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import torch
from ..preprocess import stgcn_window

class STGCNEnsemble:
    """Nine frozen D97 B0 STGCN fold-models, three seeds per fold, mean softmax.

    Crucially every fold model uses statistics fitted only on that fold training
    split. Seeds 42/43/44 of one fold share those fold-specific statistics.
    """
    def __init__(self,checkpoints:list[str],fold_meta:list[str],tuning_dir:str,device:str="cuda"):
        t=Path(tuning_dir).resolve(); st=t.parent
        for p in (str(t),str(st)):
            if p not in sys.path: sys.path.insert(0,p)
        from model_tuning import build_tuned_model
        self.device=torch.device(device); self.members=[]; self.seeds=[]; self.folds=[]
        stats={}
        for meta_path in fold_meta:
            meta=json.loads(Path(meta_path).read_text(encoding="utf-8"))
            s=meta["coordinate_normalization"]["standardization_train_only"]
            cv=meta.get("cv_fold")
            fid=int(cv["fold_id"]) if isinstance(cv,dict) else int(cv)
            stats[fid]=(float(s["mean_x"]),float(s["mean_y"]),float(s["std_x"]),float(s["std_y"]))
        self.fold_stats=stats; self.fold_meta={}
        for mp in fold_meta:
            mm=json.loads(Path(mp).read_text(encoding="utf-8")); cv=mm.get("cv_fold")
            fid=int(cv["fold_id"]) if isinstance(cv,dict) else int(cv)
            self.fold_meta[fid]=mp
        for p in checkpoints:
            ck=torch.load(p,map_location="cpu",weights_only=False)
            name=Path(p).name; m=re.search(r"seed(\d+)_fold(\d+)",name)
            if not m: raise ValueError("cannot parse seed/fold from "+name)
            seed,fid=int(m.group(1)),int(m.group(2))
            if fid not in self.fold_stats: raise ValueError(f"fold {fid} missing normalization")
            mc=ck["model_config"]
            model=build_tuned_model(ck["variant"],norm_axis=ck.get("args",{}).get("c1_norm_axis","neighbor"),eps=ck.get("args",{}).get("c1_eps",1e-6),reliability_mode=ck.get("reliability_mode","raw"),dropout=float(ck.get("dropout",0.0)),in_channels=int(mc["in_channels"]),num_class=int(mc["num_class"]),graph_args=mc["graph_args"],edge_importance_weighting=bool(mc.get("edge_importance_weighting",True)))
            mm=model.load_state_dict(ck["state_dict"],strict=True)
            model=model.to(self.device).eval()
            self.members.append((seed,fid,model)); self.seeds.append(seed); self.folds.append(fid)
        self.model_name="STGCN B0 + horizontal-flip augmentation, D97 9-checkpoint ensemble"
        self.member_param_count=int(sum(p.numel() for p in self.members[0][2].parameters()))
        self.param_count=int(sum(sum(p.numel() for p in mem[2].parameters()) for mem in self.members))
        if len(self.members)!=9: raise ValueError(f"expected 9 STGCN models, got {len(self.members)}")

    @torch.inference_mode()
    def predict_instances(self, instances: list) -> np.ndarray:
        if len(instances)!=8: raise ValueError("video window must have exactly T=8 SkeletonInstance items")
        allp=[]
        for seed,fid,model in self.members:
            mx,my,sx,sy=self.fold_stats[fid]
            x=stgcn_window(instances,mx,my,sx,sy)  # (1,4,8,14,1), already standardized for this fold
            t=torch.from_numpy(x).to(self.device)
            allp.append(torch.softmax(model(t),dim=1).detach().float().cpu().numpy()[0])
        out=np.mean(np.stack(allp,axis=0),axis=0).astype(np.float32)
        return out/np.maximum(out.sum(),1e-12)
