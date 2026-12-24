from __future__ import annotations
import copy, math, os, sys, time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
import numpy as np
import torch
from .preprocess import (CLASS_NAMES, CLASS_CN, KEYPOINT_NAMES, SKELETON_EDGES, SkeletonInstance,
                         make_instance, mlp_features, stgcn_window)
from .risk import RiskEngine
from .tracker import Observation, Tracker

SCHEMA_VERSION="miner-demo-1.0"
DEVICE_NAME=""

def utc_now(): return datetime.now(timezone.utc).isoformat(timespec="seconds")
def _sync(device):
    if torch.device(device).type=="cuda": torch.cuda.synchronize()
@contextmanager
def _timed(timings: dict, key: str, device):
    _sync(device); a=time.perf_counter()
    try: yield
    finally:
        _sync(device); timings[key]=timings.get(key,0.0)+(time.perf_counter()-a)*1000.0

def _finite_float(v):
    f=float(v); return f if math.isfinite(f) else None

def _keypoint_rows(kp,sc,mask):
    rows=[]
    for i in range(14):
        rows.append([_finite_float(kp[i,0]),_finite_float(kp[i,1]),_finite_float(sc[i]),bool(mask[i])])
    return rows

def _behavior_from_probs(probs,class_names,is_temporal,window_start=None,window_end=None):
    p=np.asarray(probs,dtype=np.float64)
    if p.shape!=(len(class_names),) or not np.isfinite(p).all(): raise ValueError("bad class probability vector")
    i=int(np.argmax(p)); nm=str(class_names[i])
    return {"class_id":i,"name":nm,"name_cn":CLASS_CN.get(nm,nm),"probability":float(p[i]),"probabilities":[float(x) for x in p.tolist()],"is_temporal":bool(is_temporal),"window_start_frame":window_start,"window_end_frame":window_end}

def _keypoint_quality(inst:SkeletonInstance):
    v=np.asarray(inst.valid_mask,dtype=bool); sc=np.asarray(inst.pixel_confidence,dtype=np.float64)
    return {"valid_keypoints":int(v.sum()),"mean_keypoint_confidence":(float(np.mean(sc[np.isfinite(sc)])) if np.isfinite(sc).any() else None),"valid_mean_keypoint_confidence":(float(np.mean(sc[v])) if v.any() else None)}

class DemoRuntime:
    """Loads all frozen models once. No model is trained or changed by this demo."""
    def __init__(self,cfg:dict):
        self.cfg=cfg; self.device=torch.device(str(cfg.get("device","cuda")))
        if self.device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("配置要求 CUDA，但 torch.cuda.is_available() 为 False")
        self.class_names=list(cfg["classification"]["class_names"])
        if tuple(self.class_names)!=tuple(CLASS_NAMES): raise ValueError("demo class_names must equal the frozen training class order")
        os.environ["TORCH_HOME"]=str(cfg["paths"]["torch_home"])
        from .vision.detector import PersonDetector
        from .vision.pose import PoseEstimator
        from .classifiers.mlp_classifier import MLPEnsemble
        from .classifiers.stgcn_classifier import STGCNEnsemble
        self.detector=PersonDetector(cfg["detector"],device=str(self.device))
        self.pose=PoseEstimator(cfg["pose"],device=str(self.device))
        self.mlp=MLPEnsemble(cfg["classification"]["mlp_checkpoints"],cfg["paths"]["mlp_work"],device=str(self.device))
        self.stgcn=STGCNEnsemble(cfg["classification"]["stgcn_checkpoints"],cfg["classification"]["stgcn_fold_meta"],cfg["paths"]["stgcn_tuning"],device=str(self.device))
        self.risk=RiskEngine(cfg["risk"],self.class_names)
        self.window_T=int(cfg["classification"]["window_T"]); self.window_stride=int(cfg["classification"]["window_stride"])
        if self.window_T!=8: raise ValueError("these trained STGCN checkpoints require T=8")
        self.device_name=torch.cuda.get_device_name(0) if self.device.type=="cuda" else "cpu"

    def metadata(self):
        fs={str(k):{"mean_x":v[0],"mean_y":v[1],"std_x":v[2],"std_y":v[3]} for k,v in self.stgcn.fold_stats.items()}
        return {"schema_version":SCHEMA_VERSION,"device":str(self.device),"device_name":self.device_name,
                "class_names":list(self.class_names),"keypoint_names":list(KEYPOINT_NAMES),"skeleton_edges":[list(e) for e in SKELETON_EDGES],
                "detector":{"model_name":self.detector.model_name,"score_threshold":self.detector.score_threshold,"max_persons":self.detector.max_persons,"nms_iou":self.detector.nms_iou,"containment":self.detector.containment},
                "pose":{"model_name":self.pose.model_name,"config":self.cfg["pose"]["config"],"checkpoint":self.cfg["pose"]["checkpoint"]},
                "photo_behavior":{"model_name":self.mlp.model_name,"variant":"M0 MLP 56->128->64->8","members":self.mlp.members,"param_count_total":self.mlp.param_count,"param_count_per_member":self.mlp.member_param_count,"aggregation":"mean of 3 softmax outputs"},
                "video_behavior":{"model_name":self.stgcn.model_name,"variant":"STGCN B0 (D97, horizontal-flip augmentation, trained dense all-start)","window_T":self.window_T,"window_stride":self.window_stride,"channels":["x_std","y_std","confidence","valid_mask"],"folds":[0,1,2],"seeds":[42,43,44],"param_count_total":self.stgcn.param_count,"param_count_per_member":self.stgcn.member_param_count,"fold_train_standardization":fs,"aggregation":"mean of 9 fold/seed softmax outputs; each member uses its own fold-train statistics"},
                "risk":{"weights":{c:float(self.risk.weights[i]) for i,c in enumerate(self.class_names)},"thresholds":{"low":self.risk.t_low,"medium":self.risk.t_mid,"high":self.risk.t_high},"scale_max":100.0,"formula":"score = 100 * sum_c p_c * w_c","validated":False,"disclaimer":self.risk.disclaimer},
                "limits":{"photo":"single-frame MLP; no temporal context","video":"requires tracking, T=8 contiguous same-track frames; D97 model is an overlapping-window research model, not a safety-certified detector","demo_is_not_independent_test":True,"fps_note":"DsLMF source timestamps/FPS are absent; the bundled demo videos were encoded at an 8 fps playback timebase only."}}


    def _base_result(self,mode,status,filename,input_meta,warnings,timings,t0,n_frames=None):
        _sync(self.device); total=(time.perf_counter()-t0)*1000.0
        perf={"wall_ms":round(total,3),"measured_on":self.device_name}
        if n_frames is not None:
            perf.update({"frames":int(n_frames),"fps_end_to_end":round(n_frames/(total/1000.0),3) if total>0 else None,"mean_ms_per_frame":round(total/n_frames,3) if n_frames else None})
        if self.device.type=="cuda":
            perf.update({"gpu_peak_allocated_mib":round(torch.cuda.max_memory_allocated()/1048576.0,2),"gpu_peak_reserved_mib":round(torch.cuda.max_memory_reserved()/1048576.0,2),"memory_note":"torch.cuda peak after reset at job start; includes loaded ensembles plus inference activations"})
        return {"schema_version":SCHEMA_VERSION,"mode":mode,"status":status,"created_at":utc_now(),"filename":filename,"input":input_meta,"device":str(self.device),"device_name":self.device_name,
                "warnings":warnings,"timings_ms":{k:round(v,3) for k,v in timings.items()},"timings_ms_total":round(total,3),"performance":perf,
                "class_names":list(self.class_names),"keypoint_names":list(KEYPOINT_NAMES),"skeleton_edges":[list(e) for e in SKELETON_EDGES],
                "risk_policy":{"weights":{c:float(self.risk.weights[i]) for i,c in enumerate(self.class_names)},"thresholds":{"low":self.risk.t_low,"medium":self.risk.t_mid,"high":self.risk.t_high},"scale_max":100.0,"formula":"score = 100 * sum_c p_c * w_c","validated":False,"disclaimer":self.risk.disclaimer,"confidence_note":"软最大概率未校准；它与关键点置信度和危险分是不同量。"}}

    def analyze_image_rgb(self,rgb:np.ndarray,filename:str="image.jpg")->dict:
        """Photo path only: detector -> RTMPose -> per-person 56-d features -> M0 ensemble."""
        t0=time.perf_counter(); timings={}; warnings=[]; w=int(rgb.shape[1]); h=int(rgb.shape[0])
        if self.device.type=="cuda": torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            with _timed(timings,"detect",self.device): dets=self.detector.detect(rgb)
            if not dets:
                warnings.append("未检测到人体，未产生行为或危险分。")
                r=self._base_result("photo","no_person",filename,{"filename":filename,"width":w,"height":h},warnings,timings,t0)
                r["photo"]={"is_temporal":False,"persons":[],"notes":["照片仅支持单帧 MLP 行为分类；没有时序上下文，不执行 STGCN 或跟踪。"]}; return r
            bb=np.asarray([d.bbox for d in dets],dtype=np.float32)
            with _timed(timings,"pose",self.device): kps,scs=self.pose.estimate(np.ascontiguousarray(rgb[:,:,::-1]),bb)
            insts=[]; ok=[]
            for i,(d,k,s) in enumerate(zip(dets,kps,scs)):
                try:
                    inst=make_instance(d.bbox,k,s,w,h); insts.append(inst); ok.append(True)
                except Exception as e:
                    insts.append(None); ok.append(False); warnings.append(f"person {i}: 无法建成骨架输入: {e}")
            usable=[i for i in range(len(dets)) if ok[i] and int(insts[i].valid_mask.sum())>0]
            probs=np.zeros((len(dets),len(self.class_names)),dtype=np.float32)
            if usable:
                feats=np.stack([mlp_features(insts[i],self.mlp.mean_x,self.mlp.mean_y,self.mlp.std_x,self.mlp.std_y) for i in usable]).astype(np.float32)
                with _timed(timings,"classify",self.device): probs[usable]=self.mlp.predict_batch(feats)
            persons=[]; missing=0
            for i,(d,inst) in enumerate(zip(dets,insts)):
                q=_keypoint_quality(inst) if inst is not None else {"valid_keypoints":0,"mean_keypoint_confidence":None,"valid_mean_keypoint_confidence":None}
                if i not in usable:
                    missing+=1; warnings.append(f"person {i}: 没有合法关键点（valid_mask 全0），不输出行为与危险分。")
                    beh=None; rk=None
                else:
                    beh=_behavior_from_probs(probs[i],self.class_names,False); rk=self.risk.score_probabilities(probs[i])
                persons.append({"person_id":i,"bbox":[float(x) for x in d.bbox],"detection_score":float(d.score),"keypoints":_keypoint_rows(kps[i],scs[i],inst.valid_mask if inst is not None else np.zeros(14,dtype=bool)),"keypoint_quality":q,"behavior":beh,"risk":rk})
            status="completed" if missing==0 else "partial"
            r=self._base_result("photo",status,filename,{"filename":filename,"width":w,"height":h},warnings,timings,t0)
            r["photo"]={"is_temporal":False,"persons":persons,"notes":["照片仅支持单帧 MLP 行为分类；没有时序上下文，不执行 STGCN 或跟踪。","危险分是演示启发式，不是安全裁定。"]}
            return r

    def analyze_image_file(self,path:str|Path,filename:Optional[str]=None)->dict:
        from PIL import Image, ImageOps
        p=Path(path)
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert("RGB"); rgb=np.asarray(im,dtype=np.uint8).copy()
        r=self.analyze_image_rgb(rgb,filename or p.name); r["input"]["file_bytes"]=int(p.stat().st_size); return r


    def analyze_video_file(self,path:str|Path,filename:Optional[str]=None,progress_cb:Optional[Callable[[float,str],None]]=None)->dict:
        """Video path: per-frame detect -> RTMPose -> online track -> T=8 window -> 9-model STGCN."""
        vendor=str(self.cfg["paths"]["vendor"])
        if vendor not in sys.path: sys.path.insert(0,vendor)
        import cv2
        p=Path(path); t0=time.perf_counter(); timings={}; warnings=[]; frames=[]; windows=[]; skipped_no_valid=0; no_person_frames=0
        if self.device.type=="cuda": torch.cuda.reset_peak_memory_stats()
        cap=cv2.VideoCapture(str(p))
        if not cap.isOpened(): raise ValueError("无法用 OpenCV 打开视频文件："+p.name)
        declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); fpsv=float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps=fpsv if math.isfinite(fpsv) and fpsv>0 else None
        if fps is None: warnings.append("视频未报告有效 FPS；timestamp_s 为空，但帧索引仍完整。")
        tracker=Tracker(); n=0; w=h=0
        try:
            with torch.inference_mode():
                while True:
                    with _timed(timings,"decode",self.device): ok,bfr=cap.read()
                    if not ok: break
                    i=n; n+=1; h,w=bfr.shape[:2]; rgb=np.ascontiguousarray(bfr[:,:,::-1])
                    with _timed(timings,"detect",self.device): dets=self.detector.detect(rgb)
                    obs=[]
                    if dets:
                        bb=np.asarray([d.bbox for d in dets],dtype=np.float32)
                        with _timed(timings,"pose",self.device): kps,scs=self.pose.estimate(np.ascontiguousarray(bfr),bb)
                        for d,k,s in zip(dets,kps,scs):
                            inst=make_instance(d.bbox,k,s,w,h)
                            obs.append(Observation(bbox=np.asarray(d.bbox,dtype=np.float32),xy_norm=inst.xy_norm,confidence=inst.confidence,valid_mask=inst.valid_mask,extra={"instance":inst,"det_score":float(d.score),"raw_keypoints":k,"raw_scores":s}))
                    else: no_person_frames+=1
                    with _timed(timings,"track",self.device): trs=tracker.update(i,obs)
                    fpeople=[]
                    for o,tr in zip(obs,trs):
                        if tracker.window_due(tr,T=self.window_T,stride=self.window_stride):
                            hist=[oo.extra["instance"] for oo in tr.history]
                            total_valid=sum(int(ii.valid_mask.sum()) for ii in hist)
                            if total_valid==0:
                                skipped_no_valid+=1
                            else:
                                with _timed(timings,"classify",self.device): pr=self.stgcn.predict_instances(hist)
                                beh=_behavior_from_probs(pr,self.class_names,True,i-self.window_T+1,i)
                                rsk=self.risk.score_probabilities(pr)
                                tr.current_behavior={"behavior":beh,"risk":rsk}
                                windows.append({"track_id":int(tr.id),"window_start_frame":i-self.window_T+1,"window_end_frame":i,"class_id":beh["class_id"],"name":beh["name"],"name_cn":beh["name_cn"],"probability":beh["probability"],"probabilities":beh["probabilities"],"risk_score":rsk["score"],"risk_level":rsk["level"]})
                        inst=o.extra["instance"]; q=_keypoint_quality(inst)
                        person={"track_id":int(tr.id),"track_age_frames":int(tr.age),"bbox":[float(x) for x in o.bbox],"detection_score":float(o.extra["det_score"]),"keypoints":_keypoint_rows(o.extra["raw_keypoints"],o.extra["raw_scores"],o.valid_mask),"keypoint_quality":q,"behavior":None,"risk":None}
                        cb=tr.current_behavior
                        if cb is not None:
                            beh=copy.deepcopy(cb["behavior"]); beh["age_frames"]=int(i-beh["window_end_frame"]); beh["fresh"]=bool(beh["age_frames"]==0); person["behavior"]=beh; person["risk"]=copy.deepcopy(cb["risk"])
                        fpeople.append(person)
                    frames.append({"index":i,"timestamp_s":round(i/fps,4) if fps else None,"persons":fpeople})
                    if progress_cb is not None:
                        den=declared if declared>0 else max(n+1,1); progress_cb(min(0.99,(i+1)/den),"infer")
        finally: cap.release()
        if n==0: raise ValueError("视频中没有可解码帧")
        if declared>0 and abs(declared-n)>0: warnings.append(f"容器声明帧数 {declared}，实际解码 {n} 帧；统计按实际解码。")
        if no_person_frames: warnings.append(f"{no_person_frames}/{n} 帧未检测到人体，这些帧无骨架/行为输出。")
        if skipped_no_valid: warnings.append(f"{skipped_no_valid} 个到期窗口没有任何合法关键点，已跳过行为分类。")
        if not windows: warnings.append("没有轨迹达到连续 T=8 帧，因此时序行为/危险分不可用；单帧骨架仍显示。")
        if no_person_frames==n: status="no_person"
        elif not windows: status="insufficient_temporal"
        else: status="completed"
        inp={"filename":filename or p.name,"width":w,"height":h,"file_bytes":int(p.stat().st_size),"fps":fps,"frame_count":n,"declared_frame_count":declared,"duration_s":round(n/fps,4) if fps else None,"fps_note":"FPS read from the input container. Demo clips were encoded at 8 fps playback timebase; DsLMF source FPS is unknown."}
        r=self._base_result("video",status,filename or p.name,inp,warnings,timings,t0,n_frames=n)
        tracks={}
        for fr in frames:
            for pp in fr["persons"]:
                tid=pp["track_id"]; e=tracks.setdefault(tid,{"track_id":tid,"first_frame":fr["index"],"last_frame":fr["index"],"frames":0})
                e["last_frame"]=fr["index"]; e["frames"]+=1
        for tid,e in tracks.items(): e["windows"]=sum(1 for ww in windows if ww["track_id"]==tid)
        r["video"]={"fps":fps,"frame_count":n,"duration_s":round(n/fps,4) if fps else None,"window_T":self.window_T,"window_stride":self.window_stride,"frames":frames,"tracks":list(tracks.values()),"window_predictions":windows,
          "notes":["视频使用 D97 密集全起点模型：track 在连续第 8 帧首次给行为，之后每新增 1 帧（stride=1）评估最后 8 帧。","缺失帧/IoU 或姿态歧义会断轨；新 track 需要重新累计 8 帧，不跨缺帧拼接。","当前窗口帧号差均为 1；这里的帧号是视频解码索引，不是原始 DsLMF 帧号。","危险 = 100 * sum_p(p_c * w_c) 是演示启发式，不是伤害概率或安全认证。"]}
        return r
