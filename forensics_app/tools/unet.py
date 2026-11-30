"""Set 10 — U-Net food/drink segmentation on TrayDataset (model trained in notebooks/unet.ipynb)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, simpledialog

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

SET10_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "set10"
INPUT_SIZE = (128, 208)  # (H, W) used in the notebook
FIRST_FOOD = 5  # TrayDataset class ids >= 5 are food or drink


@lru_cache(maxsize=2)
def _load_unet(path: Path):
    """Load a checkpoint saved as a raw ``state_dict`` or as ``{"state_dict": ..., ...}``."""
    import torch

    from .unet_net import UNet

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    meta = checkpoint if "state_dict" in checkpoint else {}
    base = state["enc1.0.weight"].shape[0]  # channels of the first block = ``base``
    model = UNet(base=base)
    model.load_state_dict(state)
    model.eval()
    return model, tuple(meta.get("input_size", INPUT_SIZE))


def predict_food_probability(image: Image.Image, model_path: Path) -> np.ndarray:
    """Return the per-pixel food probability at the image's original size."""
    import torch
    import torch.nn.functional as F

    model, (h, w) = _load_unet(model_path)
    resized = np.array(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))
    x = torch.from_numpy(resized).permute(2, 0, 1).float().div(255).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.sigmoid(model(x))
        probs = F.interpolate(probs, size=(image.height, image.width), mode="bilinear", align_corners=False)
    return probs[0, 0].numpy()


def gt_mask_path(image_path: Path | None) -> Path | None:
    """TrayDataset layout: .../XTest/x.jpg -> .../yTest/x.png (None if absent)."""
    if image_path is None or not image_path.parent.name.startswith("X"):
        return None
    folder = image_path.parent.parent / ("y" + image_path.parent.name[1:])
    mask = folder / f"{image_path.stem}.png"
    return mask if mask.exists() else None


def read_food_mask(path: Path) -> np.ndarray:
    """Class-id mask -> binary food mask (True where class id >= FIRST_FOOD)."""
    with Image.open(path) as img:
        mask = np.asarray(img)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask >= FIRST_FOOD


def dice(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    inter = np.logical_and(pred, target).sum()
    return float((2 * inter + eps) / (pred.sum() + target.sum() + eps))


def overlay(image: Image.Image, mask: np.ndarray, color=(255, 0, 0), alpha: float = 0.45) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB")).astype(np.float32)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(color, dtype=np.float32)
    return rgb.astype(np.uint8)


def render_segmentation_figure(
    image: Image.Image, probs: np.ndarray, pred: np.ndarray, gt: np.ndarray | None, score: float | None
) -> Image.Image:
    panels = [("Input image", np.asarray(image.convert("RGB")), None),
              ("Food probability", probs, "magma"),
              ("Prediction (red)", overlay(image, pred), None)]
    if gt is not None:
        panels.append((f"Ground truth (green)  Dice = {score:.2f}", overlay(image, gt, color=(0, 200, 0)), None))

    figure = Figure(figsize=(4 * len(panels), 3.4))
    for ax, (title, data, cmap) in zip(figure.subplots(1, len(panels)), panels):
        ax.imshow(data, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    figure.tight_layout()
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")


class UNetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "U-Net food segmentation"
    category = "Set 10"
    description = "Segment food and drink on a tray with our U-Net; shows Dice if the TrayDataset mask exists."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        filename = filedialog.askopenfilename(
            title="Select U-Net weights", parent=parent, initialdir=SET10_MODELS_DIR,
            filetypes=[("PyTorch weights", "*.pt *.pth")],
        )
        if not filename:
            return None
        threshold = simpledialog.askfloat("U-Net", "Probability threshold (0–1):", parent=parent,
                                          initialvalue=0.5, minvalue=0.0, maxvalue=1.0)
        if threshold is None:
            return None

        image = document.current
        probs = predict_food_probability(image, Path(filename))
        pred = probs > threshold

        gt, score = None, None
        mask_path = gt_mask_path(document.path)
        if mask_path is not None:
            gt = read_food_mask(mask_path)
            if gt.shape != pred.shape:  # image was edited/resized in the app
                gt = None
            else:
                score = dice(pred, gt)

        output = render_segmentation_figure(image, probs, pred, gt, score)
        details = {"Model": Path(filename).name, "Threshold": threshold,
                   "Food pixels": f"{pred.mean():.1%}"}
        message = f"Food/drink covers {pred.mean():.1%} of the image."
        if score is not None:
            details["GT food pixels"] = f"{gt.mean():.1%}"
            details["Dice"] = f"{score:.3f}"
            message += f" Dice vs ground truth: {score:.3f}."
        return ToolResult(image=output, message=message, details=details)
