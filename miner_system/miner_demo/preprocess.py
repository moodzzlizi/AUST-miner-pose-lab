from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

NUM_KEYPOINTS = 14
KEYPOINT_NAMES = ("left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle","top_head","neck")
# teammate RTMPose-M-Skeleton-v1.0 14-edge topology (symmetric layout, root=neck 13)
SKELETON_EDGES = ((13,12),(13,0),(0,2),(2,4),(13,1),(1,3),(3,5),(0,6),(6,7),(7,1),(6,8),(8,10),(7,9),(9,11))
CLASS_NAMES = ("walking","sitting","standing","operation","stoop","lean_against","tumble","climb_over")
CLASS_CN = {"walking":"行走","sitting":"坐姿","standing":"站立","operation":"操作","stoop":"俯身","lean_against":"倚靠","tumble":"摔倒","climb_over":"攀爬"}

@dataclass
class SkeletonInstance:
    """One detected person, in the exact contract used by both trained classifiers."""
    xy_norm: np.ndarray          # (14,2) float32, (pixel - bbox_center)/sqrt(bbox_area)
    confidence: np.ndarray       # (14,) float32, raw [0,1] only where valid
    valid_mask: np.ndarray       # (14,) bool
    pixel_confidence: np.ndarray # (14,) float32, original RTMPose scores, for display
    mean_keypoint_conf: float

def valid_mask_for(keypoints: np.ndarray, scores: np.ndarray, width: int, height: int) -> np.ndarray:
    kp=np.asarray(keypoints,dtype=np.float64); sc=np.asarray(scores,dtype=np.float64)
    if kp.shape != (NUM_KEYPOINTS,2) or sc.shape != (NUM_KEYPOINTS,):
        raise ValueError(f"bad pose shape: {kp.shape}, {sc.shape}")
    return np.isfinite(kp).all(axis=1) & np.isfinite(sc) & (kp[:,0]>=0) & (kp[:,0]<width) & (kp[:,1]>=0) & (kp[:,1]<height) & (sc>=0) & (sc<=1)

def make_instance(bbox_xyxy: Sequence[float], keypoints: np.ndarray, scores: np.ndarray, width: int, height: int) -> SkeletonInstance:
    b=np.asarray(bbox_xyxy,dtype=np.float64).reshape(-1)
    if b.size != 4: raise ValueError("bbox must have 4 xyxy values")
    if not np.isfinite(b).all(): raise ValueError("non-finite bbox")
    x1,y1,x2,y2=map(float,b)
    bw=max(0.0,x2-x1); bh=max(0.0,y2-y1); scale=float(np.sqrt(max(bw*bh,0.0)))
    if not np.isfinite(scale) or scale<1e-6: raise ValueError("degenerate bbox")
    kp=np.asarray(keypoints,dtype=np.float64).reshape(NUM_KEYPOINTS,2)
    sc=np.asarray(scores,dtype=np.float64).reshape(NUM_KEYPOINTS)
    m=valid_mask_for(kp,sc,width,height)
    cx=(x1+x2)/2.0; cy=(y1+y2)/2.0
    xy=((kp-np.array([cx,cy]))/scale).astype(np.float32)
    conf=np.where(m,sc,0.0).astype(np.float32)
    pixconf=sc.astype(np.float32)
    return SkeletonInstance(xy, conf, m.astype(bool), pixconf, float(pixconf.mean()) if pixconf.size else 0.0)

def mlp_features(inst: SkeletonInstance, mean_x: float, mean_y: float, std_x: float, std_y: float) -> np.ndarray:
    f=np.zeros((NUM_KEYPOINTS,4),dtype=np.float32)
    v=inst.valid_mask
    f[v,0]=(inst.xy_norm[v,0]-mean_x)/std_x
    f[v,1]=(inst.xy_norm[v,1]-mean_y)/std_y
    f[v,2]=inst.confidence[v]
    f[v,3]=1.0
    return f.reshape(-1)

def stgcn_window(instances: Sequence[SkeletonInstance], mean_x: float, mean_y: float, std_x: float, std_y: float) -> np.ndarray:
    """Return float32 (1,4,T,14,1) exactly matching the saved training arrays."""
    T=len(instances)
    out=np.zeros((1,4,T,NUM_KEYPOINTS,1),dtype=np.float32)
    for t,inst in enumerate(instances):
        v=inst.valid_mask
        out[0,0,t,v,0]=(inst.xy_norm[v,0]-mean_x)/std_x
        out[0,1,t,v,0]=(inst.xy_norm[v,1]-mean_y)/std_y
        out[0,2,t,v,0]=inst.confidence[v]
        out[0,3,t,v,0]=1.0
    return np.ascontiguousarray(out)

def softmax(logits: np.ndarray) -> np.ndarray:
    x=np.asarray(logits,dtype=np.float64); x=x-np.max(x,axis=-1,keepdims=True); e=np.exp(x)
    return (e/e.sum(axis=-1,keepdims=True)).astype(np.float32)
