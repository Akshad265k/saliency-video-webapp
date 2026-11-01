"""Optional MobileNetV3 saliency inference compatible with the uploaded Colab notebook.

A checkpoint from the notebook must be placed in app/models/ before this engine is enabled.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
CHECKPOINT_CANDIDATES = (
    MODEL_DIR / "saliency_model_epoch4.pth",
    MODEL_DIR / "saliency_model_stable.pth",
    MODEL_DIR / "saliency_model_cpu.pth",
)


def checkpoint_path() -> Path | None:
    return next((path for path in CHECKPOINT_CANDIDATES if path.exists()), None)


def neural_status() -> dict[str, Any]:
    path = checkpoint_path()
    if path is None:
        return {
            "available": False,
            "reason": "No trained checkpoint found. Add saliency_model_epoch4.pth to app/models/.",
        }
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as exc:  # torchvision can fail if torch versions mismatch
        return {
            "available": False,
            "reason": f"Checkpoint found, but PyTorch/torchvision could not load: {type(exc).__name__}.",
        }
    return {"available": True, "reason": f"Checkpoint ready: {path.name}"}


class NeuralSaliencyEngine:
    """MobileNetV3-Small encoder/decoder using notebook-compatible layer shapes."""
    name = "MobileNetV3 neural saliency"

    def __init__(self, checkpoint: Path):
        try:
            import torch
            import torch.nn as nn
            from torchvision import models
        except Exception as exc:
            raise RuntimeError(
                "The neural engine requires the optional PyTorch dependencies. See README.md."
            ) from exc

        class LightweightSaliencyModel(nn.Module):
            def __init__(self):
                super().__init__()
                backbone = models.mobilenet_v3_small(weights=None)
                self.features = backbone.features
                self.decoder = nn.Sequential(
                    nn.Conv2d(576, 128, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=8, mode="bilinear", align_corners=True),
                    nn.Conv2d(128, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True),
                    nn.Conv2d(32, 1, kernel_size=1),
                    nn.Sigmoid(),
                )

            def forward(self, x):
                return self.decoder(self.features(x))

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LightweightSaliencyModel().to(self.device)
        try:
            checkpoint_data = torch.load(str(checkpoint), map_location=self.device, weights_only=True)
        except TypeError:  # compatibility with older PyTorch releases
            checkpoint_data = torch.load(str(checkpoint), map_location=self.device)
        state = checkpoint_data.get("model_state_dict", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
        if not isinstance(state, dict):
            raise RuntimeError("The checkpoint does not contain a model state dictionary.")
        try:
            self.model.load_state_dict(state, strict=True)
        except Exception as exc:
            raise RuntimeError(
                "The checkpoint architecture does not match the MobileNetV3 model in the notebook."
            ) from exc
        self.model.eval()

    def saliency(self, frame_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        image = rgb.astype(np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        tensor = torch.from_numpy(np.transpose(image, (2, 0, 1)).copy()).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            prediction = self.model(tensor).squeeze().detach().cpu().numpy()
        saliency = cv2.resize(prediction, (w, h), interpolation=cv2.INTER_CUBIC)
        saliency = np.nan_to_num(saliency, nan=0.0, posinf=0.0, neginf=0.0)
        minimum, maximum = float(saliency.min()), float(saliency.max())
        saliency = (saliency - minimum) / (maximum - minimum + 1e-8)
        return np.clip(saliency, 0.0, 1.0).astype(np.float32)
