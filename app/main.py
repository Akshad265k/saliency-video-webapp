"""FastAPI entrypoint for Saliency Lab."""
from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .neural import neural_status
from .pipeline import process_video
from .saliency import check_ffmpeg, probe_video

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
STORAGE_DIR = ROOT_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
JOBS_DIR = STORAGE_DIR / "jobs"
MODEL_DIR = APP_DIR / "models"
for directory in (UPLOAD_DIR, JOBS_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_DURATION_SECONDS = int(os.getenv("MAX_DURATION_SECONDS", "180"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

app = FastAPI(title="Saliency Lab", version="1.0.0", description="Saliency-aware video preprocessing and comparison.")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/files", StaticFiles(directory=str(STORAGE_DIR)), name="files")


def update_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        if job_id not in JOBS:
            return
        JOBS[job_id].update(updates)
        JOBS[job_id]["updated_at"] = time.time()


def run_job(job_id: str, source_path: Path, config: dict[str, Any]) -> None:
    update_job(job_id, status="processing", progress=2, stage="Starting", message="Preparing the video pipeline.")
    try:
        result = process_video(
            job_id,
            source_path,
            JOBS_DIR / job_id,
            config,
            lambda progress, stage, message: update_job(
                job_id, progress=progress, stage=stage, message=message
            ),
        )
        update_job(job_id, status="completed", progress=100, stage="Complete", message="Comparison is ready.", result=result)
    except Exception as exc:
        update_job(job_id, status="failed", progress=100, stage="Failed", message="Processing could not be completed.", error=str(exc)[-5000:])


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        check_ffmpeg()
        ffmpeg_ok = True
        ffmpeg_message = "FFmpeg and ffprobe found."
    except Exception as exc:
        ffmpeg_ok = False
        ffmpeg_message = str(exc)
    return {"ok": True, "ffmpeg_available": ffmpeg_ok, "ffmpeg_message": ffmpeg_message}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    try:
        check_ffmpeg()
        ffmpeg_available, ffmpeg_reason = True, "Ready"
    except Exception as exc:
        ffmpeg_available, ffmpeg_reason = False, str(exc)
    neural = neural_status()
    return {
        "max_upload_mb": MAX_UPLOAD_MB,
        "max_duration_seconds": MAX_DURATION_SECONDS,
        "ffmpeg_available": ffmpeg_available,
        "ffmpeg_reason": ffmpeg_reason,
        "neural_available": neural["available"],
        "neural_reason": neural["reason"],
    }


@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    method: str = Form("classical"),
    max_blend: float = Form(0.15),
    blur_sigma: float = Form(1.0),
    gamma: float = Form(1.4),
    temporal_smoothing: float = Form(0.25),
    crf: int = Form(23),
) -> dict[str, Any]:
    original_filename = Path(video.filename or "uploaded_video.mp4").name
    extension = Path(original_filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Use an MP4, MOV, M4V, MKV, WebM, or AVI video.")
    if method not in {"classical", "neural"}:
        raise HTTPException(status_code=400, detail="Unknown saliency engine.")
    if not 0.0 <= max_blend <= 0.6:
        raise HTTPException(status_code=400, detail="Maximum blur blend must be between 0 and 0.60.")
    if not 0.0 <= blur_sigma <= 5.0:
        raise HTTPException(status_code=400, detail="Blur radius must be between 0 and 5.")
    if not 0.5 <= gamma <= 3.0:
        raise HTTPException(status_code=400, detail="Gamma must be between 0.5 and 3.")
    if not 0.0 <= temporal_smoothing < 0.9:
        raise HTTPException(status_code=400, detail="Temporal smoothing must be between 0 and 0.89.")
    if not 18 <= crf <= 32:
        raise HTTPException(status_code=400, detail="CRF must be between 18 and 32.")
    if not check_ffmpeg_available():
        raise HTTPException(status_code=503, detail="FFmpeg is required. Install it and restart the app.")
    if method == "neural" and not neural_status()["available"]:
        raise HTTPException(status_code=400, detail=neural_status()["reason"])

    job_id = uuid.uuid4().hex
    upload_folder = UPLOAD_DIR / job_id
    upload_folder.mkdir(parents=True, exist_ok=True)
    source_path = upload_folder / f"original{extension}"
    bytes_written = 0
    try:
        with source_path.open("wb") as target:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_MB * 1024 * 1024:
                    target.close()
                    source_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_UPLOAD_MB} MB upload limit.")
                target.write(chunk)
    finally:
        await video.close()
    if bytes_written == 0:
        source_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        metadata = probe_video(source_path)
    except Exception as exc:
        source_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"The video could not be read: {exc}") from exc
    if metadata["duration_seconds"] <= 0:
        source_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not determine the video's duration.")
    if metadata["duration_seconds"] > MAX_DURATION_SECONDS:
        source_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail=f"Keep videos under {MAX_DURATION_SECONDS} seconds for this prototype.")

    settings = {
        "method": method,
        "max_blend": float(max_blend),
        "blur_sigma": float(blur_sigma),
        "gamma": float(gamma),
        "temporal_smoothing": float(temporal_smoothing),
        "crf": int(crf),
    }
    now = time.time()
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "stage": "Queued",
            "message": "Upload complete; waiting for the pipeline.",
            "created_at": now,
            "updated_at": now,
            "filename": original_filename,
            "upload_size_bytes": bytes_written,
            "metadata": metadata,
            "settings": settings,
            "result": None,
            "error": None,
        }
    background_tasks.add_task(run_job, job_id, source_path, settings)
    return {"job_id": job_id, "status": "queued", "filename": original_filename}


def check_ffmpeg_available() -> bool:
    try:
        check_ffmpeg()
        return True
    except Exception:
        return False


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found. The server may have restarted; please upload the video again.")
        # Return a shallow copy so responses do not expose the mutable shared object.
        return dict(job)
