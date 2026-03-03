"""
backend/explain.py
------------------
Attention heatmap, GradCAM, and ground-truth bounding box helpers.
No UI code here — pure ML / image-processing logic.
"""

import csv as _csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from qwen_vl_utils import process_vision_info

from backend.model import model, processor
from backend.inference import diagnose

# ---------------------------------------------------------------------------
# Ground-truth bounding boxes (VinBigData train.csv)
# ---------------------------------------------------------------------------

BBOX_CSV = "test_images/train.csv/train.csv"
BBOX_DB  = {}   # {image_id: [(class_name, x_min, y_min, x_max, y_max), ...]}
try:
    with open(BBOX_CSV, newline="", encoding="utf-8") as _f:
        for _row in _csv.DictReader(_f):
            if _row["x_min"].strip():
                BBOX_DB.setdefault(_row["image_id"], []).append((
                    _row["class_name"],
                    float(_row["x_min"]), float(_row["y_min"]),
                    float(_row["x_max"]), float(_row["y_max"]),
                ))
    print(f"[Lingshu] BBox DB  : {len(BBOX_DB)} images with ground truth")
except Exception as _e:
    print(f"[Lingshu] BBox DB  : not loaded ({_e})")

CLASS_COLORS = {
    "Aortic enlargement":  "#FF4444",
    "Atelectasis":         "#FF8800",
    "Calcification":       "#FFEE00",
    "Cardiomegaly":        "#44FF44",
    "Consolidation":       "#00FFFF",
    "ILD":                 "#4488FF",
    "Infiltration":        "#AA44FF",
    "Lung Opacity":        "#FF44FF",
    "Nodule/Mass":         "#FF4488",
    "Other lesion":        "#88FF44",
    "Pleural effusion":    "#44FF88",
    "Pleural thickening":  "#FF8844",
    "Pneumothorax":        "#44FFFF",
    "Pulmonary fibrosis":  "#FF88FF",
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _jet(x: np.ndarray) -> np.ndarray:
    """Pure-numpy jet colormap. x: float32 [0,1] → float32 [H,W,3]."""
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _draw_bboxes(image: Image.Image, image_id: str) -> tuple:
    """
    Draw ground-truth bounding boxes from BBOX_DB onto a copy of the image.
    Returns (annotated_image, list_of_class_names_found).
    """
    boxes = BBOX_DB.get(image_id, [])
    if not boxes:
        return image, []
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    lw = max(2, annotated.width // 500)
    for class_name, x_min, y_min, x_max, y_max in boxes:
        color = CLASS_COLORS.get(class_name, "#FFFFFF")
        draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=lw)
        draw.text((x_min + lw, max(0, y_min - 14)), class_name, fill=color)
    found = list({b[0] for b in boxes})
    return annotated, found


# ---------------------------------------------------------------------------
# Attention heatmap
# ---------------------------------------------------------------------------

def _get_attention_heatmap(image: Image.Image) -> tuple:
    """
    Extract attention weights from the last vision encoder block and overlay
    them as a heatmap on the input image.
    Returns (heatmap_overlay: PIL.Image, method_description: str).
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": "Describe."},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, padding=True, return_tensors="pt"
    )

    grid_thw = inputs.get("image_grid_thw")
    pixel_values = inputs["pixel_values"].to(model.device)
    grid_thw_dev = grid_thw.to(model.device) if grid_thw is not None else None

    T, H_p, W_p = (grid_thw[0].tolist() if grid_thw is not None else (1, None, None))

    captured = {}

    def _qkv_hook(module, args, output):
        captured["qkv"] = output.detach().cpu().float()

    last_attn = model.visual.blocks[-1].attn
    hook = last_attn.qkv.register_forward_hook(_qkv_hook)

    try:
        with torch.no_grad():
            model.visual(pixel_values, grid_thw=grid_thw_dev)
    finally:
        hook.remove()

    if "qkv" in captured:
        qkv = captured["qkv"]
        N, C3 = qkv.shape
        C = C3 // 3
        num_heads = last_attn.num_heads
        head_dim  = last_attn.head_dim

        q, k, _ = qkv.split(C, dim=-1)
        q = q.reshape(N, num_heads, head_dim).permute(1, 0, 2)
        k = k.reshape(N, num_heads, head_dim).permute(1, 0, 2)

        scale = head_dim ** -0.5
        attn  = torch.bmm(q, k.transpose(1, 2)) * scale
        attn  = torch.softmax(attn, dim=-1)

        importance = attn.mean(dim=0).mean(dim=0).numpy()
        method = (f"Attention weights — last vision encoder block "
                  f"(avg {num_heads} heads, {N} patches → {H_p}×{W_p} grid)")
    else:
        return image, "Hook did not fire — heatmap unavailable"

    N = len(importance)
    if H_p and W_p and int(H_p) * int(W_p) == N:
        grid = importance.reshape(int(H_p), int(W_p))
    else:
        side = max(1, int(N ** 0.5))
        pad  = np.zeros(side * side, dtype=np.float32)
        pad[:N] = importance
        grid = pad.reshape(side, side)

    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)

    img_rgb   = np.array(image, dtype=np.float32) / 255.0
    H_img, W_img = img_rgb.shape[:2]

    grid_pil     = Image.fromarray((grid * 255).astype(np.uint8))
    grid_resized = np.array(
        grid_pil.resize((W_img, H_img), Image.BILINEAR), dtype=np.float32
    ) / 255.0

    heatmap_rgb = _jet(grid_resized)
    alpha   = 0.45
    blended = (1.0 - alpha) * img_rgb + alpha * heatmap_rgb
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(blended), method


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def explain_and_diagnose(filepath) -> tuple:
    """
    Run full diagnosis + attention heatmap + ground-truth bounding boxes.
    Accepts a filepath (from gr.Image type='filepath').
    Returns (heatmap_with_boxes, report_md).
    """
    if filepath is None:
        return None, "⚠️ Please upload a medical image."

    image    = Image.open(filepath).convert("RGB")
    image_id = Path(filepath).stem

    img_small = image.copy()
    img_small.thumbnail((1024, 1024), Image.LANCZOS)

    report = diagnose(img_small)
    heatmap, method = _get_attention_heatmap(img_small)

    if heatmap.size != image.size:
        heatmap = heatmap.resize(image.size, Image.BILINEAR)

    heatmap, found = _draw_bboxes(heatmap, image_id)

    if found:
        gt_note = f"\n\n---\n**Ground truth (CSV):** {', '.join(sorted(found))}"
    else:
        gt_note = ("\n\n---\n*No ground truth bounding boxes found for this image. "
                   "Upload a VinBigData image whose filename is its image\u00a0ID.*")

    report_with_note = (
        report
        + "\n\n---\n**Heatmap method:** " + method
        + "\n\n> Red/yellow = high model attention | Blue = low attention"
        + "\n\n> Coloured rectangles = radiologist ground truth bounding boxes"
        + gt_note
    )
    return heatmap, report_with_note


def run_gradcam(filepath) -> tuple:
    """Thin wrapper for Tab 4 — passes globals into gradcam_explainer module."""
    try:
        from gradcam_explainer import gradcam_explain_and_diagnose as _gradcam_explain
        gradcam_available = True
    except ImportError as _e:
        gradcam_available = False
        gradcam_err = str(_e)

    if not gradcam_available:
        return None, f"gradcam_explainer.py not found ({gradcam_err})."
    if filepath is None:
        return None, "⚠️ Please upload a medical image."

    return _gradcam_explain(
        model=model,
        processor=processor,
        filepath=filepath,
        bbox_db=BBOX_DB,
        class_colors=CLASS_COLORS,
        draw_bboxes_fn=_draw_bboxes,
        diagnose_fn=diagnose,
    )
