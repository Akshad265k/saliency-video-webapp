"""Video processing pipeline for the Saliency Lab web app."""
from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .neural import NeuralSaliencyEngine, checkpoint_path
from .saliency import (
    check_ffmpeg,
    probe_video,
    psnr,
    run_command,
    saliency_guided_preprocess,
    saliency_weighted_psnr,
    spectral_residual_saliency,
)

ProgressFn = Callable[[int, str, str], None]


def _video_writer_command(width: int, height: int, fps: float, output_path: Path, crf: int, audio_source: Path | None = None) -> list[str]:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s:v", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
    ]
    if audio_source is not None:
        command += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a?"]
    else:
        command += ["-map", "0:v:0"]
    command += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ]
    if audio_source is not None:
        command += ["-c:a", "aac", "-b:a", "128k"]
    command += ["-movflags", "+faststart", str(output_path)]
    return command


def _start_writer(command: list[str]) -> subprocess.Popen:
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _finish_writer(writer: subprocess.Popen, label: str) -> None:
    if writer.stdin and not writer.stdin.closed:
        writer.stdin.close()
    stderr = writer.stderr.read().decode("utf-8", errors="replace") if writer.stderr else ""
    code = writer.wait()
    if code != 0:
        raise RuntimeError(f"FFmpeg could not finish the {label} video. {stderr[-2500:]}")


def _encode_baseline(source_path: Path, output_path: Path, crf: int) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source_path),
        "-map", "0:v:0", "-map", "0:a?", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", str(output_path),
    ]
    run_command(command)


def _save_jpeg(path: Path, image: np.ndarray, quality: int = 82) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not save preview image: {path.name}")
    path.write_bytes(encoded.tobytes())


def _evaluate(
    source_path: Path,
    baseline_path: Path,
    adaptive_path: Path,
    max_evaluation_frames: int = 240,
) -> dict[str, Any]:
    captures = [cv2.VideoCapture(str(path)) for path in (source_path, baseline_path, adaptive_path)]
    try:
        if not all(cap.isOpened() for cap in captures):
            raise RuntimeError("Could not reopen one or more videos for quality evaluation.")
        source_count = int(captures[0].get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, math.ceil(source_count / max_evaluation_frames)) if source_count > 0 else 1
        names = ("standard", "saliency")
        sums = {name: {"psnr_db": 0.0, "saliency_weighted_psnr_db": 0.0} for name in names}
        evaluated = 0
        frame_index = 0
        while True:
            frames = []
            for cap in captures:
                ok, frame = cap.read()
                if not ok:
                    frames = []
                    break
                frames.append(frame)
            if not frames:
                break
            if frame_index % stride == 0:
                source, baseline, adaptive = frames
                h, w = source.shape[:2]
                aligned = []
                for candidate in (baseline, adaptive):
                    if candidate.shape[:2] != (h, w):
                        candidate = cv2.resize(candidate, (w, h), interpolation=cv2.INTER_CUBIC)
                    aligned.append(candidate)
                baseline, adaptive = aligned
                # Keep the notebook's saliency-weighted metric definition for comparability.
                importance = spectral_residual_saliency(source)
                for name, candidate in (("standard", baseline), ("saliency", adaptive)):
                    sums[name]["psnr_db"] += psnr(source, candidate)
                    sums[name]["saliency_weighted_psnr_db"] += saliency_weighted_psnr(source, candidate, importance)
                evaluated += 1
            frame_index += 1
    finally:
        for cap in captures:
            cap.release()
    if evaluated == 0:
        raise RuntimeError("No matching frames were available for quality evaluation.")
    return {
        "frames_evaluated": evaluated,
        "sampling_note": f"Averages across {evaluated} frame(s), sampled every {stride} frame(s).",
        "standard": {metric: value / evaluated for metric, value in sums["standard"].items()},
        "saliency": {metric: value / evaluated for metric, value in sums["saliency"].items()},
    }


def process_video(
    job_id: str,
    source_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    progress: ProgressFn,
) -> dict[str, Any]:
    check_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir = output_dir / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    metadata = probe_video(source_path)
    fps = float(metadata["fps"])
    crf = int(config["crf"])
    source_size = source_path.stat().st_size

    progress(5, "Validating video", "Reading frame rate, dimensions, and audio streams.")
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not decode this video. Try an MP4 or MOV file.")
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width, height = source_width - source_width % 2, source_height - source_height % 2
    if width < 32 or height < 32:
        capture.release()
        raise RuntimeError("Video dimensions are too small to process.")
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    expected_frames = reported_frames if reported_frames > 0 else max(1, int(metadata["duration_seconds"] * fps))

    method = str(config.get("method", "classical"))
    if method == "neural":
        path = checkpoint_path()
        if path is None:
            capture.release()
            raise RuntimeError("The neural engine was selected, but no trained .pth checkpoint was found in app/models/.")
        engine = NeuralSaliencyEngine(path)
        method_label = engine.name
    else:
        engine = None
        method_label = "Classical spectral-residual saliency"

    baseline_path = output_dir / "standard_h264.mp4"
    adaptive_path = output_dir / "saliency_aware_h264.mp4"
    heatmap_video_path = output_dir / "saliency_heatmap.mp4"

    progress(9, "Encoding reference", "Creating the standard H.264 reference with the same CRF setting.")
    _encode_baseline(source_path, baseline_path, crf)

    adaptive_writer = _start_writer(_video_writer_command(width, height, fps, adaptive_path, crf, source_path))
    heatmap_writer = _start_writer(_video_writer_command(width, height, fps, heatmap_video_path, min(22, crf)))
    sample_count = min(6, expected_frames)
    sample_indices = {int(x) for x in np.linspace(0, max(0, expected_frames - 1), num=max(1, sample_count))}
    previous_saliency: np.ndarray | None = None
    actual_frames = 0
    temporal = float(config["temporal_smoothing"])
    max_blend = float(config["max_blend"])
    blur_sigma = float(config["blur_sigma"])
    gamma = float(config["gamma"])
    progress_interval = max(1, expected_frames // 35)
    try:
        assert adaptive_writer.stdin is not None and heatmap_writer.stdin is not None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = frame[:height, :width]
            if frame.shape[0] != height or frame.shape[1] != width:
                raise RuntimeError("A decoded frame had unexpected dimensions; try a constant-frame-rate MP4.")

            importance = engine.saliency(frame) if engine is not None else spectral_residual_saliency(frame)
            if previous_saliency is not None and temporal > 0:
                importance = ((1.0 - temporal) * importance + temporal * previous_saliency).astype(np.float32)
            importance = np.clip(importance, 0.0, 1.0)
            adaptive_frame = saliency_guided_preprocess(
                frame, importance, max_blend=max_blend, blur_sigma=blur_sigma, gamma=gamma
            )
            heatmap = cv2.applyColorMap(np.uint8(np.clip(importance, 0, 1) * 255), cv2.COLORMAP_TURBO)
            adaptive_writer.stdin.write(adaptive_frame.tobytes())
            heatmap_writer.stdin.write(heatmap.tobytes())

            if actual_frames in sample_indices:
                overlay = cv2.addWeighted(frame, 0.62, heatmap, 0.38, 0)
                prefix = f"frame_{actual_frames:06d}"
                _save_jpeg(heatmap_dir / f"{prefix}_original.jpg", frame)
                _save_jpeg(heatmap_dir / f"{prefix}_map.jpg", heatmap)
                _save_jpeg(heatmap_dir / f"{prefix}_overlay.jpg", overlay)

            previous_saliency = importance
            actual_frames += 1
            if actual_frames % progress_interval == 0 or actual_frames == expected_frames:
                proportion = min(1.0, actual_frames / max(1, expected_frames))
                progress(12 + int(63 * proportion), "Analyzing frames", f"Saliency maps computed for {actual_frames:,} frame(s).")
    except BrokenPipeError as exc:
        raise RuntimeError("FFmpeg stopped accepting frames during processing. Check FFmpeg installation and video format.") from exc
    finally:
        capture.release()
        # Both writers are finalized, even if one output reported an error.
        _finish_writer(adaptive_writer, "saliency-aware")
        _finish_writer(heatmap_writer, "heatmap")

    if actual_frames == 0:
        raise RuntimeError("No frames were decoded from the uploaded video.")
    progress(80, "Measuring quality", "Comparing the standard and saliency-aware encodes against the uploaded source.")
    metrics = _evaluate(source_path, baseline_path, adaptive_path)
    baseline_size = baseline_path.stat().st_size
    adaptive_size = adaptive_path.stat().st_size
    size_reduction = (1.0 - adaptive_size / max(1, baseline_size)) * 100.0

    heatmaps = []
    for frame_index in sorted(sample_indices):
        prefix = f"frame_{frame_index:06d}"
        overlay_path = heatmap_dir / f"{prefix}_overlay.jpg"
        if not overlay_path.exists():
            continue
        seconds = frame_index / fps
        heatmaps.append({
            "frame": frame_index,
            "time_seconds": round(seconds, 2),
            "time_label": f"{int(seconds // 60):02d}:{seconds % 60:05.2f}",
            "original_url": f"/files/jobs/{job_id}/heatmaps/{prefix}_original.jpg",
            "map_url": f"/files/jobs/{job_id}/heatmaps/{prefix}_map.jpg",
            "overlay_url": f"/files/jobs/{job_id}/heatmaps/{prefix}_overlay.jpg",
        })

    progress(96, "Preparing results", "Finalizing video previews and downloadable files.")
    return {
        "method": method,
        "method_label": method_label,
        "video": {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "duration_seconds": round(actual_frames / fps, 3),
            "frames_processed": actual_frames,
            "source_size_bytes": source_size,
            "standard_size_bytes": baseline_size,
            "saliency_size_bytes": adaptive_size,
            "standard_url": f"/files/jobs/{job_id}/standard_h264.mp4",
            "saliency_url": f"/files/jobs/{job_id}/saliency_aware_h264.mp4",
            "heatmap_url": f"/files/jobs/{job_id}/saliency_heatmap.mp4",
            "source_url": f"/files/uploads/{job_id}/{source_path.name}",
        },
        "metrics": {
            "size_reduction_percent": round(size_reduction, 2),
            "standard_psnr_db": round(metrics["standard"]["psnr_db"], 3),
            "saliency_psnr_db": round(metrics["saliency"]["psnr_db"], 3),
            "standard_weighted_psnr_db": round(metrics["standard"]["saliency_weighted_psnr_db"], 3),
            "saliency_weighted_psnr_db": round(metrics["saliency"]["saliency_weighted_psnr_db"], 3),
            "frames_evaluated": metrics["frames_evaluated"],
            "sampling_note": metrics["sampling_note"],
        },
        "heatmaps": heatmaps,
        "settings": config,
        "processing_seconds": round(time.time() - started, 2),
        "notes": [
            "Standard and saliency-aware videos use the same H.264 CRF value for a more direct size comparison.",
            "Positive size reduction means the saliency-aware output is smaller; a negative value means it is larger for this clip.",
            "Saliency-weighted PSNR is a custom diagnostic from the notebook, not a standardized perceptual-quality metric.",
            "The default classical saliency map highlights visually unusual spatial patterns; it is not semantic object detection.",
        ],
    }
