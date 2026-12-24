from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLD=0.30
AMBIGUITY_MARGIN=0.05
POSE_WEIGHT=0.10
POSE_CONF=0.30

@dataclass
class Observation:
    bbox: np.ndarray          # (4,) xyxy pixel
    xy_norm: np.ndarray       # (14,2) bbox-centered/square-root-area scaled
    confidence: np.ndarray    # (14,) valid [0,1] or 0 where invalid
    valid_mask: np.ndarray    # (14,) bool
    extra: dict = field(default_factory=dict)

@dataclass
class Track:
    id: int
    age: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=8))
    current_behavior: Optional[dict] = None
    last_bbox: Any = None

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1,ay1,ax2,ay2=map(float,a); bx1,by1,bx2,by2=map(float,b)
    ix1=max(ax1,bx1); iy1=max(ay1,by1); ix2=min(ax2,bx2); iy2=min(ay2,by2)
    inter=max(0.0,ix2-ix1)*max(0.0,iy2-iy1)
    aa=max(0.0,ax2-ax1)*max(0.0,ay2-ay1); ba=max(0.0,bx2-bx1)*max(0.0,by2-by1)
    return inter/(aa+ba-inter+1e-9)

def pose_distance(a: Observation, b: Observation) -> float:
    both=(a.valid_mask.astype(bool)&b.valid_mask.astype(bool)&(a.confidence>=POSE_CONF)&(b.confidence>=POSE_CONF))
    if int(both.sum())<2: return 1.0
    d=np.linalg.norm(a.xy_norm[both].astype(np.float64)-b.xy_norm[both].astype(np.float64),axis=1)
    return float(np.clip(float(np.mean(d)),0.0,2.0))

def match_assignments(prev: list[Observation], cur: list[Observation]) -> dict[int,int]:
    """Same one-to-one IoU + 0.10*pose-cost assignment and ambiguity break as training."""
    n_prev,n_cur=len(prev),len(cur)
    if n_prev==0 or n_cur==0: return {}
    INF=1e6
    cost=np.full((n_prev,n_cur),INF,dtype=np.float64)
    for i,a in enumerate(prev):
        for j,b in enumerate(cur):
            v=iou_xyxy(a.bbox,b.bbox)
            if v<IOU_THRESHOLD: continue
            cost[i,j]=1.0-v+POSE_WEIGHT*pose_distance(a,b)
    rows,cols=linear_sum_assignment(cost)
    out={}
    for r,c in zip(rows.tolist(),cols.tolist()):
        if cost[r,c]>=INF: continue
        row_alt=np.min(np.delete(cost[r],c)) if n_cur>1 else INF
        col_alt=np.min(np.delete(cost[:,c],r)) if n_prev>1 else INF
        if min(float(row_alt),float(col_alt))-float(cost[r,c]) < AMBIGUITY_MARGIN:
            continue  # ambiguous link: break instead of guessing an identity
        out[c]=r
    return out

class Tracker:
    """Online, frame-by-frame tracker. A missed frame permanently ends a track."""
    def __init__(self):
        self.prev_tracks: list[Track]=[]
        self.prev_obs: list[Observation]=[]
        self.next_id=1
        self.registry: dict[int,dict]= {}
        self.ambiguous_breaks=0

    def update(self, frame_index: int, observations: list[Observation]) -> list[Track]:
        m=match_assignments(self.prev_obs, observations)
        active=[None]*len(observations)
        # count how many current observations had a valid cost but lost due to a close alternative
        for c,obs in enumerate(observations):
            if c in m:
                tr=self.prev_tracks[m[c]]
            else:
                tr=Track(id=self.next_id); self.next_id+=1
                self.registry[tr.id]={"track_id":tr.id,"first_frame":frame_index,"last_frame":frame_index,"windows":[]}
            tr.age+=1; tr.history.append(obs); tr.last_bbox=obs.bbox.copy(); active[c]=tr
            reg=self.registry[tr.id]; reg["last_frame"]=frame_index
        self.prev_tracks=active; self.prev_obs=observations
        return active

    def window_due(self, track: Track, T=8, stride=4) -> bool:
        return len(track.history)==T and track.age>=T and ((track.age-T)%stride==0 if stride else track.age==T)
