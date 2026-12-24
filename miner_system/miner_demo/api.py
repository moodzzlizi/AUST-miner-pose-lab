from __future__ import annotations
"""FastAPI app for the minimal miner demo (lazy-loads the frozen models)."""
import asyncio, json, logging, re, threading, uuid
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import load_config, ensure_dirs
from .pipeline import DemoRuntime

logger=logging.getLogger("miner_demo")
BASE_DIR=Path(__file__).resolve().parent
FRONTEND_DIR=BASE_DIR/"frontend"
MAX_UPLOAD_BYTES=100*1024*1024
IMAGE_EXTS={".jpg",".jpeg",".png",".bmp",".webp"}
VIDEO_EXTS={".mp4",".avi",".mov",".mkv",".webm"}

app=FastAPI(title="矿工姿态与行为识别 Demo", version="0.1.0", description="研究演示，不是安全告警系统。")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_runtime: Optional[DemoRuntime]=None
_runtime_lock=threading.Lock()
_infer_lock=threading.Lock()
_jobs_dir: Optional[Path]=None

def _config() -> dict:
    return load_config()

def _jobs_path() -> Path:
    global _jobs_dir
    if _jobs_dir is None:
        cfg=_config(); ensure_dirs(cfg); _jobs_dir=Path(cfg["paths"]["jobs"])
    return _jobs_dir

def get_runtime() -> DemoRuntime:
    """Load all frozen models once; first call can take several seconds."""
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                logger.info("Loading demo runtime (device=cuda)")
                _runtime=DemoRuntime(_config())
    return _runtime

@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR/"index.html")

@app.get("/api/v1/health")
def health():
    rt=_runtime
    return {"status":"ok","model_loaded":rt is not None,"device":str(rt.device) if rt else None,"device_name":rt.device_name if rt else None,"demo_only":True}

@app.get("/api/v1/metadata")
def metadata():
    return get_runtime().metadata()

def _job_id() -> str:
    return uuid.uuid4().hex[:12]

def _job_dir_or_404(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}",job_id): raise HTTPException(404,"job not found")
    d=_jobs_path()/job_id
    if not d.is_dir(): raise HTTPException(404,"job not found")
    return d

def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def _write_json(path: Path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding="utf-8")

async def _save_upload(upload: UploadFile, dest: Path) -> None:
    total=0
    with dest.open("wb") as f:
        while True:
            b=await upload.read(1024*1024)
            if not b: break
            total+=len(b)
            if total>MAX_UPLOAD_BYTES:
                raise HTTPException(413,f"file too large; limit {MAX_UPLOAD_BYTES//(1024*1024)} MiB")
            f.write(b)
    if total==0: raise HTTPException(400,"empty upload")

def _make_job_id() -> str:
    jid=_job_id()
    while (_jobs_path()/jid).exists(): jid=_job_id()
    return jid

def _list_jobs(limit:int=20):
    d=_jobs_path(); items=[]
    for x in d.iterdir():
        if x.is_dir() and (x/"job.json").is_file():
            try: items.append(_read_json(x/"job.json"))
            except Exception: continue
    items.sort(key=lambda m: m.get("created_at") or "", reverse=True)
    return items[:limit]

@app.get("/api/v1/jobs")
def list_jobs():
    items=_list_jobs()
    return {"jobs":[{"job_id":m["job_id"],"mode":m["mode"],"filename":m["filename"],"status":m["status"],"created_at":m["created_at"]} for m in items]}

@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str):
    d=_job_dir_or_404(job_id)
    return {"job_id":job_id,"job":_read_json(d/"job.json"),"result":_read_json(d/"result.json"),"job_url":f"/api/v1/jobs/{job_id}","input_url":f"/api/v1/jobs/{job_id}/input"}

@app.get("/api/v1/jobs/{job_id}/result")
def get_job_result(job_id: str):
    return _read_json(_job_dir_or_404(job_id)/"result.json")

@app.get("/api/v1/jobs/{job_id}/input")
def get_job_input(job_id: str):
    d=_job_dir_or_404(job_id); candidates=[p for p in d.iterdir() if p.is_file() and p.name.startswith("input.")]
    if not candidates: raise HTTPException(404,"input not found")
    return FileResponse(candidates[0],filename=_read_json(d/"job.json").get("filename") or candidates[0].name)

def _stored(payload: dict, mode: str, filename: str, job_id: str) -> dict:
    payload["job_id"]=job_id; payload["artifact_paths"]={"result":f"/api/v1/jobs/{job_id}/result","input":f"/api/v1/jobs/{job_id}/input"}
    return payload

@app.post("/api/v1/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    filename=Path(file.filename or "image").name; ext=Path(filename).suffix.lower()
    if ext not in IMAGE_EXTS: raise HTTPException(415,"image extension must be one of jpg/jpeg/png/bmp/webp")
    jid=_make_job_id(); d=_jobs_path()/jid; d.mkdir(parents=True,exist_ok=True); src=d/("input"+ext)
    try:
        await _save_upload(file,src)
        def work():
            rt=get_runtime()
            with _infer_lock: return rt.analyze_image_file(src,filename)
        r=await asyncio.to_thread(work)
        r=_stored(r,"photo",filename,jid)
        _write_json(d/"result.json",r)
        meta={"job_id":jid,"mode":"photo","filename":filename,"status":r["status"],"created_at":r["created_at"],"elapsed_ms":r["timings_ms_total"],"size_bytes":r["input"].get("file_bytes")}
        _write_json(d/"job.json",meta)
        return {"job_id":jid,"result":r,"job_url":f"/api/v1/jobs/{jid}","input_url":f"/api/v1/jobs/{jid}/input"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("image inference failed")
        raise HTTPException(400,f"image inference failed: {type(e).__name__}: {e}")

@app.post("/api/v1/analyze/video")
async def analyze_video(file: UploadFile = File(...)):
    filename=Path(file.filename or "video").name; ext=Path(filename).suffix.lower()
    if ext not in VIDEO_EXTS: raise HTTPException(415,"video extension must be one of mp4/avi/mov/mkv/webm")
    jid=_make_job_id(); d=_jobs_path()/jid; d.mkdir(parents=True,exist_ok=True); src=d/("input"+ext)
    try:
        await _save_upload(file,src)
        def work():
            rt=get_runtime()
            with _infer_lock: return rt.analyze_video_file(src,filename)
        r=await asyncio.to_thread(work)
        r=_stored(r,"video",filename,jid)
        _write_json(d/"result.json",r)
        meta={"job_id":jid,"mode":"video","filename":filename,"status":r["status"],"created_at":r["created_at"],"elapsed_ms":r["timings_ms_total"],"size_bytes":r["input"].get("file_bytes"),"frame_count":r["input"].get("frame_count")}
        _write_json(d/"job.json",meta)
        return {"job_id":jid,"result":r,"job_url":f"/api/v1/jobs/{jid}","input_url":f"/api/v1/jobs/{jid}/input"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("video inference failed")
        raise HTTPException(400,f"video inference failed: {type(e).__name__}: {e}")

@app.get("/api/v1/model-card")
def model_card():
    return _read_json(BASE_DIR/"model_card.json")
