"""Classical saliency and saliency-guided preprocessing from the Colab MVP."""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def spectral_residual_saliency(frame_bgr: np.ndarray, analysis_width: int = 256) -> np.ndarray:
    """Return a classical spectral-residual saliency map normalized to [0, 1]."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty or invalid.")

    height, width = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, float(analysis_width) / max(width, height))
    small_w = max(32, int(round(width * scale)))
    small_h = max(32, int(round(height * scale)))
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    image = small.astype(np.float32) / 255.0

    spectrum = np.fft.fft2(image)
    log_amplitude = np.log(np.abs(spectrum) + 1e-8).astype(np.float32)
    phase = np.angle(spectrum)
    average_log_amplitude = cv2.blur(log_amplitude, (3, 3))
    residual = log_amplitude - average_log_amplitude
    reconstructed = np.exp(residual + 1j * phase)
    saliency_small = np.abs(np.fft.ifft2(reconstructed)) ** 2
    saliency_small = cv2.GaussianBlur(
        saliency_small.astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=2.0
    )
    saliency = cv2.resize(
        saliency_small, (width, height), interpolation=cv2.INTER_CUBIC
    ).astype(np.float32)
    saliency = np.nan_to_num(saliency, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.percentile(saliency, (5, 99))
    if high - low < 1e-8:
        return np.zeros((height, width), dtype=np.float32)
    saliency = (saliency - low) / (high - low)
    return np.clip(saliency, 0.0, 1.0).astype(np.float32)


def saliency_guided_preprocess(
    frame_bgr: np.ndarray,
    saliency: np.ndarray,
    max_blend: float = 0.15,
    blur_sigma: float = 1.0,
    gamma: float = 1.4,
) -> np.ndarray:
    """Mildly blur less-salient pixels while retaining detail in salient pixels."""
    if not 0.0 <= max_blend <= 1.0:
        raise ValueError("max_blend must be between 0 and 1")
    if saliency.shape != frame_bgr.shape[:2]:
        raise ValueError("Saliency map dimensions must match the frame.")
    if blur_sigma < 0:
        raise ValueError("blur_sigma cannot be negative")

    importance = np.clip(saliency.astype(np.float32), 0.0, 1.0)
    if blur_sigma == 0 or max_blend == 0:
        return frame_bgr.copy()
    blurred = cv2.GaussianBlur(
        frame_bgr, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
    )
    alpha = max_blend * np.power(1.0 - importance, gamma)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), sigmaX=4.0)
    alpha = np.clip(alpha, 0.0, max_blend)[..., None]
    result = frame_bgr.astype(np.float32) * (1.0 - alpha) + blurred.astype(np.float32) * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    error = reference.astype(np.float32) - candidate.astype(np.float32)
    mse = float(np.mean(error * error))
    return 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def saliency_weighted_psnr(
    reference: np.ndarray, candidate: np.ndarray, saliency: np.ndarray
) -> float:
    """Custom diagnostic metric; this is not a standardized video-quality score."""
    error = reference.astype(np.float32) - candidate.astype(np.float32)
    per_pixel_mse = np.mean(error * error, axis=2)
    weights = 0.15 + 0.85 * np.power(np.clip(saliency, 0.0, 1.0), 1.5)
    weighted_mse = float(np.sum(per_pixel_mse * weights) / (np.sum(weights) + 1e-12))
    return 99.0 if weighted_mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / weighted_mse)


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError(
            "FFmpeg and ffprobe are required but were not found on PATH. Install FFmpeg, then restart the app."
        )


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or str(exc))[-4000:]
        raise RuntimeError(f"Media command failed: {' '.join(command[:5])} …\n{details}") from exc


def probe_video(path: str | Path) -> dict[str, Any]:
    check_ffmpeg()
    result = run_command([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames",
        "-of", "json", str(path),
    ])
    import json
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if not video:
        raise RuntimeError("The uploaded file does not contain a readable video stream.")

    def parse_rate(value: str | None) -> float:
        try:
            numerator, denominator = (value or "0/1").split("/", 1)
            den = float(denominator)
            return float(numerator) / den if den else 0.0
        except (ValueError, ZeroDivisionError):
            return 0.0

    format_info = data.get("format", {})
    try:
        duration = float(format_info.get("duration", 0.0))
    except (ValueError, TypeError):
        duration = 0.0
    try:
        frame_count = int(video.get("nb_frames", 0) or 0)
    except (ValueError, TypeError):
        frame_count = 0
    fps = parse_rate(video.get("avg_frame_rate")) or parse_rate(video.get("r_frame_rate")) or 30.0
    if not np.isfinite(fps) or fps < 1 or fps > 240:
        fps = 30.0
    try:
        size = int(format_info.get("size", Path(path).stat().st_size))
    except (ValueError, TypeError):
        size = Path(path).stat().st_size
    return {
        "width": int(video.get("width", 0) or 0),
        "height": int(video.get("height", 0) or 0),
        "fps": float(fps),
        "duration_seconds": max(0.0, duration),
        "frame_count": max(0, frame_count),
        "size_bytes": size,
        "video_codec": video.get("codec_name", "unknown"),
        "has_audio": any(stream.get("codec_type") == "audio" for stream in streams),
    }
