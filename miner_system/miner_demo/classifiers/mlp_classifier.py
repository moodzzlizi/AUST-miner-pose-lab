from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

class MLPEnsemble:
    """Three frozen M0 (alpha=0.35 refit) networks; mean of their softmax outputs."""
    def __init__(self,checkpoints:list[str],mlp_work_dir:str,device:str="cuda"):
        p=Path(mlp_work_dir).resolve()
        if str(p) not in sys.path: sys.path.insert(0,str(p))
        from model_mlp import model_from_checkpoint
        self.device=torch.device(device); self.models=[]; self.seeds=[]; self.members=[]
        self.mean_x=None; self.mean_y=None; self.std_x=None; self.std_y=None
        for i,path in enumerate(checkpoints):
            ck=torch.load(path,map_location="cpu",weights_only=False)
            m=model_from_checkpoint(ck)
            if str(ck["variant"])!="M0": raise ValueError(f"photo demo expects M0, got {ck["variant"]} from {path}")
            m=m.to(self.device).eval(); self.models.append(m)
            n=ck["normalization"]; mx=float(n["mean_x"]); my=float(n["mean_y"]); sx=float(n["std_x"]); sy=float(n["std_y"])
            if i==0: self.mean_x,self.mean_y,self.std_x,self.std_y=mx,my,sx,sy
            if max(abs(mx-self.mean_x),abs(my-self.mean_y),abs(sx-self.std_x),abs(sy-self.std_y))>1e-9:
                raise ValueError("the three M0 checkpoints disagree on normalization")
            seed=int(ck.get("seed",-1)); self.seeds.append(seed)
            self.members.append({"path":str(path),"seed":seed,"epoch":int(ck.get("epoch",-1)),"checkpoint":"full-data refit, last epoch"})
        self.param_count=sum(sum(p.numel() for p in m.parameters()) for m in self.models)
        self.member_param_count=int(sum(p.numel() for p in self.models[0].parameters()))
        self.model_name="M0 MLP 56->128->64->8, 3-seed full-data refit ensemble"

    @torch.inference_mode()
    def predict_batch(self,features: np.ndarray) -> np.ndarray:
        f=np.asarray(features,dtype=np.float32)
        if f.ndim==1: f=f[None]
        if f.ndim!=2 or f.shape[1]!=56: raise ValueError(f"expected (N,56), got {f.shape}")
        if len(f)==0: return np.zeros((0,8),dtype=np.float32)
        x=torch.from_numpy(np.ascontiguousarray(f)).to(self.device)
        probs=[]
        for m in self.models:
            p=m(x)  # forward already returns softmax probabilities
            probs.append(p.detach().float().cpu().numpy())
        out=np.mean(np.stack(probs,axis=0),axis=0).astype(np.float32)
        out=out/np.maximum(out.sum(axis=1,keepdims=True),1e-12)
        return out
