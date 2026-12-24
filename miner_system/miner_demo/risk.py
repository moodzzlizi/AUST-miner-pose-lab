from __future__ import annotations
import numpy as np

LEVEL_CN={"low":"低（演示）","medium":"中（演示）","high":"高（演示）","critical":"极高（演示）"}

class RiskEngine:
    """Transparent DEMO-ONLY heuristic: 100 * sum(prob_c * weight_c).

    Weights and thresholds are unvalidated assumptions, not learned injury risk
    and not an approved safety rule. The risk score is kept separate from both
    keypoint confidence and behavior model probability.
    """
    def __init__(self,risk_cfg:dict,class_names:list[str]):
        self.class_names=list(class_names)
        self.weights=np.array([float(risk_cfg["weights"][c]) for c in self.class_names],dtype=np.float64)
        t=risk_cfg["thresholds"]; self.t_low=float(t["low"]); self.t_mid=float(t["medium"]); self.t_high=float(t["high"])
        if not np.isfinite(self.weights).all() or (self.weights<0).any() or (self.weights>1).any(): raise ValueError("risk weights must be finite in [0,1]")
        if not (0<=self.t_low<self.t_mid<self.t_high<=100): raise ValueError("invalid risk thresholds")
        self.disclaimer=str(risk_cfg.get("disclaimer","演示启发式，不可作为安全告警"))
    def _level(self,score:float)->str:
        if score<self.t_low: return "low"
        if score<self.t_mid: return "medium"
        if score<self.t_high: return "high"
        return "critical"
    def score_probabilities(self,probs) -> dict:
        p=np.asarray(probs,dtype=np.float64)
        if p.ndim!=1 or p.shape[0]!=len(self.class_names): raise ValueError("probability vector shape mismatch")
        if not np.isfinite(p).all() or (p<0).any(): raise ValueError("invalid probabilities")
        s=float(np.sum(p)); score=float(100.0*np.dot(p/s,self.weights))
        lv=self._level(score)
        return {"score":round(score,3),"level":lv,"level_cn":LEVEL_CN[lv],"scale_max":100.0,"computed":True,"validated":False,"disclaimer":self.disclaimer}
