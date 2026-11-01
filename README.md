# Saliency Lab — Video Compression Web App

A local web interface for the saliency-aware preprocessing workflow in `saliency_video_mvp_colab.ipynb`. The app takes one video upload and creates:

- **Standard H.264 reference** — the source re-encoded with the selected CRF.
- **Saliency-aware H.264 output** — the same clip after frame-by-frame saliency-guided preprocessing, encoded with the same CRF.
- **Saliency heatmap video** — a color-mapped saliency map for every frame in the clip.
- **Frame samples** — original frame, raw heatmap, and heatmap overlay.
- **Metrics** — file-size change, full-frame PSNR, and the notebook's custom saliency-weighted PSNR diagnostic.

The main UI is plain HTML/CSS/JavaScript. FastAPI handles uploads/jobs; OpenCV computes saliency; FFmpeg encodes browser-compatible H.264 MP4 files.

## Important model note

The uploaded notebook implements the **classical spectral-residual saliency** pipeline and also contains a MobileNetV3 encoder/decoder training/inference path. The notebook file itself does not contain a trained `.pth` checkpoint. So this app's classical engine works immediately, while the neural engine is enabled only after a compatible checkpoint is added. It will not silently use random neural weights.

The neural architecture matches the notebook's `LightweightSaliencyModel` layer shapes. Checkpoints may be named `saliency_model_epoch4.pth`, `saliency_model_stable.pth`, or `saliency_model_cpu.pth`.

## 1. Install prerequisites

### Windows

1. Install Python 3.10 or 3.11 and check **Add Python to PATH** during installation.
2. Install FFmpeg and ensure both `ffmpeg` and `ffprobe` are available on PATH. One option on a Windows machine with `winget` is:

   ```powershell
   winget install Gyan.FFmpeg
   ```

3. Open a new terminal and verify:

   ```powershell
   python --version
   ffmpeg -version
   ffprobe -version
   ```

### macOS

```bash
brew install python ffmpeg
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y python3 python3-venv ffmpeg
```

## 2. Run the app

### Windows

Double-click `run_windows.bat`, or open PowerShell in this folder and run:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```

Then open **http://127.0.0.1:8000** in your browser.

## 3. Add the MobileNetV3 model (optional)

If you have a checkpoint produced by the notebook, copy it into `app/models/`, for example:

```text
saliency-video-webapp/
  app/
    models/
      saliency_model_epoch4.pth
```

Install the optional dependencies in your activated virtual environment:

```bash
python -m pip install -r requirements-neural.txt
```

Restart the app and refresh the page. The MobileNetV3 option becomes selectable only when the checkpoint and PyTorch dependencies can be loaded. If the checkpoint is stored in Google Drive from Colab, download it from Drive to your computer first, then copy it to `app/models/`.

**Research caution:** a model checkpoint is not automatically a reliable saliency model. The notebook's tiny-subset training cells are useful as a pipeline smoke test but do not establish generalization. Validate the maps visually and evaluate with a sufficiently representative dataset before making research claims.

## Controls

- **Max blur blend:** maximum contribution from the blurred frame in low-saliency areas. Default: `0.15`.
- **Blur radius:** Gaussian blur strength. Default: `1.0`.
- **Saliency falloff (gamma):** controls how sharply blur decreases as saliency increases. Default: `1.4`.
- **Temporal smoothing:** blends the current saliency map with the previous frame's map to help reduce flicker. Default: `0.25`.
- **H.264 CRF:** the same CRF is used for the standard and saliency-aware comparison outputs. Lower values generally preserve more quality and create larger files.

The prototype limits videos to 180 seconds and 500 MB by default. Set environment variables before starting the server to adjust these limits:

```bash
MAX_DURATION_SECONDS=300 MAX_UPLOAD_MB=800 python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell:

```powershell
$env:MAX_DURATION_SECONDS="300"
$env:MAX_UPLOAD_MB="800"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Interpretation notes

- The app runs **saliency-guided preprocessing before H.264 encoding**; it does not modify H.264's internal quantization or use codec-native region-of-interest control.
- Positive size reduction means the saliency-aware result is smaller than the standard H.264 reference for this input and CRF. The result can be negative; savings are not guaranteed.
- Full-frame PSNR compares decoded output frames with the uploaded source.
- Saliency-weighted PSNR uses the notebook's custom weighting formula, based on a classical saliency map. It is an experimental diagnostic, **not a standardized perceptual metric** like VMAF.
- Results depend on source material, CRF, and the preprocessing settings. Inspect the actual videos as well as the numbers.

## Project structure

```text
saliency-video-webapp/
├── app/
│   ├── main.py             # FastAPI routes and job state
│   ├── pipeline.py         # FFmpeg/OpenCV processing and quality evaluation
│   ├── saliency.py         # Notebook-compatible classical saliency helpers
│   ├── neural.py           # Optional MobileNetV3 checkpoint loader
│   ├── models/             # Add compatible .pth weights here
│   └── static/
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── storage/                # Uploaded inputs and generated outputs
├── requirements.txt
├── requirements-neural.txt
├── run_windows.bat
└── run_mac_linux.sh
```

## Current scope

This is a local MVP intended for short research clips, not a public multi-user deployment. Job status is kept in memory and resets when the server restarts. Add authentication, durable job storage, a worker queue, retention limits, and resource quotas before exposing it to the internet.
