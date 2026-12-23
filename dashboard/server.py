#!/usr/bin/env python3
"""MuseTalk v1.5 dashboard API: saved avatar + text (or audio) -> lip-synced video on a free GPU."""
import base64
import re
import secrets
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

import avatars
import config
import voice
from scheduler import ACTIVE, Scheduler, audio_seconds

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

if not config.PASSWORD:
    sys.exit("DASHBOARD_PASSWORD is empty: set it in dashboard/.env before starting.")

app = FastAPI(title="MuseTalk v1.5 Dashboard", docs_url=None, redoc_url=None, openapi_url=None)
manager: Scheduler = None  # created at startup


def _authorized(header: str) -> bool:
    if not header.lower().startswith("basic "):
        return False
    try:
        user, _, password = base64.b64decode(header[6:]).decode("utf-8").partition(":")
    except ValueError:
        return False
    ok_user = secrets.compare_digest(user.encode(), config.USER.encode())
    ok_password = secrets.compare_digest(password.encode(), config.PASSWORD.encode())
    return ok_user and ok_password


@app.middleware("http")
async def require_login(request: Request, call_next):
    if request.url.path != "/api/health":
        if not _authorized(request.headers.get("authorization", "")):
            return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="MuseTalk"'})
        # a browser sends the saved login with cross-site requests, so refuse foreign origins
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site request refused"}, 403)
    return await call_next(request)


@app.on_event("startup")
def startup():
    global manager
    manager = Scheduler()


@app.on_event("shutdown")
def shutdown():
    manager.shutdown()


def _page(name: str):
    return FileResponse(config.STATIC_DIR / name, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/")
def home():
    return _page("index.html")


@app.get("/history")
def history_page():
    return _page("history.html")


@app.get("/assets/{name}")
def asset(name: str):
    types = {"style.css": "text/css", "common.js": "application/javascript"}
    if name not in types:
        raise HTTPException(404, "Not found")
    return FileResponse(config.STATIC_DIR / name, media_type=types[name], headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "musetalk-v15-dashboard"}


@app.get("/api/avatars")
def list_avatars():
    return {"avatars": [{k: a[k] for k in ("id", "name", "created_at", "duration", "width", "height")}
                        for a in avatars.list_all()]}


@app.get("/api/avatars/{avatar_id}/{kind}")
def avatar_media(avatar_id: str, kind: str):
    avatar = avatars.get(avatar_id)
    if not avatar or kind not in ("video", "audio"):
        raise HTTPException(404, "Not found")
    return FileResponse(avatar[kind])


@app.get("/api/voices")
def voices():
    return voice.catalogue()


@app.get("/api/gpus")
def gpus():
    try:
        return {"gpus": manager.gpus(), "queued": len(manager.waiting)}
    except Exception as exc:
        return {"gpus": [], "queued": 0, "error": str(exc)}


@app.post("/api/upload")
def upload_audio(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXTS:
        raise HTTPException(400, f"Unsupported audio format: {ext or '(none)'}")
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).stem)[:60]
    name = f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{stem}{ext}"
    dest = config.UPLOADS_DIR / name
    size = 0
    with dest.open("wb") as out:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                break
            out.write(chunk)
    if size > MAX_UPLOAD_BYTES or not audio_seconds(dest):
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "File is too large or is not readable audio")
    return {"name": name}


class GenerateRequest(BaseModel):
    avatar_id: str
    engine: str = "voxcpm"            # voxcpm | sarvam | sarvam_v4 | upload
    text: str = Field("", max_length=20000)
    language: str = "english"
    voice: str = ""
    emotion: str = "explain"
    translate: bool = True
    steps: int = Field(config.VOXCPM_STEPS, ge=1, le=100)
    upload_name: Optional[str] = None
    batch_size: int = Field(8, ge=1, le=32)
    loop_seconds: int = Field(config.LOOP_SECONDS, ge=0, le=3600)      # 0 = the whole avatar video (as much as memory allows)
    start_seconds: float = Field(0.0, ge=0)                            # where in the avatar video this clip begins
    use_float16: bool = True
    extra_margin: int = Field(10, ge=-20, le=60)
    parsing_mode: str = "jaw"
    left_cheek_width: int = Field(90, ge=20, le=160)
    right_cheek_width: int = Field(90, ge=20, le=160)


@app.post("/api/generate", status_code=202)
def generate(req: GenerateRequest):
    avatar = avatars.get(req.avatar_id)
    if not avatar:
        raise HTTPException(404, "Unknown avatar")
    if req.parsing_mode not in {"jaw", "raw", "neck"}:
        raise HTTPException(400, "parsing_mode must be 'jaw', 'raw', or 'neck'")
    if shutil.disk_usage(config.DATA_DIR).free < config.MIN_DISK_GB * 1024 ** 3:
        raise HTTPException(507, f"Less than {config.MIN_DISK_GB} GB of disk space is free")

    job_id = f"mt_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    audio_path, audio_name, chosen_voice, seconds = None, f"{job_id}.wav", "", None
    if req.engine == "upload":
        upload = config.UPLOADS_DIR / Path(req.upload_name or "").name
        if not req.upload_name or upload.suffix.lower() not in AUDIO_EXTS or not upload.is_file():
            raise HTTPException(400, "Upload an audio file first")
        audio_path, audio_name, seconds = str(upload), upload.name, audio_seconds(upload)
    else:
        if not req.text.strip():
            raise HTTPException(400, "Text is required")
        try:
            chosen_voice = voice.validate(req.engine, req.language, req.voice, req.emotion)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    manager.submit({
        "job_id": job_id, "status": "queued", "stage": "queued", "progress": 0, "detail": "Queued",
        "avatar_id": avatar["id"], "source_name": avatar["name"],
        "engine": req.engine, "voice": chosen_voice, "language": req.language,
        "emotion": req.emotion if req.engine == "voxcpm" else "",
        "steps": req.steps if req.engine == "voxcpm" else None,
        "translate": req.translate, "text": req.text.strip() if req.engine != "upload" else "",
        "audio_path": audio_path, "audio_name": audio_name, "audio_seconds": seconds,
        "gpu_id": None, "mode": "cached",
        "params": {
            "use_float16": req.use_float16, "batch_size": req.batch_size, "extra_margin": req.extra_margin,
            "parsing_mode": req.parsing_mode, "left_cheek_width": req.left_cheek_width,
            "right_cheek_width": req.right_cheek_width, "max_frames": req.loop_seconds * 25, "fps": 25, "start_frame": int(req.start_seconds * 25),
        },
        "created_at": datetime.now().isoformat(), "started_at": None, "completed_at": None,
        "output_url": None, "metrics": None, "error": None,
    })
    return _public(manager.get(job_id))


def _audio_file(job: dict) -> Optional[Path]:
    """The job's audio, only if it lies in a folder the dashboard is allowed to serve."""
    if not job.get("audio_path"):
        return None
    path = Path(job["audio_path"]).resolve()
    allowed = (config.AUDIO_DIR, config.UPLOADS_DIR, config.MUSETALK_ROOT / "data" / "audio",
               config.AVATAR_LIBRARY_DIR)
    if path.suffix.lower() in AUDIO_EXTS and path.is_file() and any(
            path.is_relative_to(root.resolve()) for root in allowed):
        return path
    return None


def _public(job: dict) -> dict:
    """Job record for the browser, without server paths."""
    view = {k: v for k, v in job.items() if k not in ("audio_path", "source_path", "excluded_gpus")}
    view["voice_url"] = f"/api/jobs/{job['job_id']}/audio" if _audio_file(job) else None
    if job.get("output_url") and not (config.OUTPUTS_DIR / f"{job['job_id']}.mp4").is_file():
        view["output_url"] = None
    return view


@app.get("/api/jobs")
def list_jobs(status: str = "", engine: str = "", q: str = "", offset: int = 0, limit: int = 50):
    jobs = sorted(manager.list(), key=lambda j: j.get("created_at") or "", reverse=True)
    if status:
        jobs = [j for j in jobs if (j.get("status") in ACTIVE if status == "active" else j.get("status") == status)]
    if engine:
        jobs = [j for j in jobs if j.get("engine", "") == engine]
    if q:
        needle = q.lower()
        jobs = [j for j in jobs if needle in " ".join(
            str(j.get(k) or "") for k in ("job_id", "source_name", "text", "spoken_text", "voice", "language")).lower()]
    offset, limit = max(0, offset), max(1, min(200, limit))
    return {"jobs": [_public(j) for j in jobs[offset:offset + limit]], "total": len(jobs)}


def _job_or_404(job_id: str) -> dict:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _public(_job_or_404(job_id))


@app.get("/api/jobs/{job_id}/audio")
def job_audio(job_id: str):
    path = _audio_file(_job_or_404(job_id))
    if not path:
        raise HTTPException(404, "No audio for this job")
    return FileResponse(path)


@app.get("/outputs/{job_id}.mp4")
def job_video(job_id: str):
    _job_or_404(job_id)
    path = config.OUTPUTS_DIR / f"{job_id}.mp4"
    if not path.is_file():
        raise HTTPException(404, "No video for this job")
    return FileResponse(path, media_type="video/mp4")


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    try:
        if not manager.delete(job_id):
            raise HTTPException(404, "Job not found")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"deleted": True, "job_id": job_id}


@app.post("/api/unload")
def unload():
    return {"unloaded_gpus": manager.unload_all()}


@app.post("/api/cache/clear")
def clear_cache():
    if manager.active_count():
        raise HTTPException(409, "Wait until all jobs finish before clearing the cache")
    removed = 0
    for entry in config.CACHE_DIR.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        else:
            entry.unlink(missing_ok=True)
    return {"cleared": removed}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=config.PORT, log_level="warning")
