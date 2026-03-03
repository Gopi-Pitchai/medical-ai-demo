"""
gradcam_explainer.py
====================
GradCAM explainability for Qwen2.5-VL vision encoder.
Imported by app_lingshu.py — do not run directly.

Public API
----------
get_gradcam_heatmap(model, processor, image)
    -> (heatmap_overlay: PIL.Image, method_str: str)

gradcam_explain_and_diagnose(
    model, processor, filepath,
    bbox_db, class_colors, draw_bboxes_fn, diagnose_fn
) -> (heatmap_with_boxes: PIL.Image, report_md: str)

Architecture notes
------------------
Qwen2.5-VL vision encoder (model.visual):
  - 32 transformer blocks; blocks[31] is full-attention (all patches)
  - Before the block loop, patches are permuted into window order via
    get_window_index(grid_thw) → window_index
  - After the block loop, the merger reduces [N_patches, 1280] →
    [N_patches/4, 3584] (spatial_merge_size=2)
  - reverse_indices = argsort(window_index) restores raster order

GradCAM strategy
----------------
  1. Hook model.visual.blocks[-1] output (before merger, in window order)
  2. Capture window_index via a forward_pre_hook on model.visual
  3. Run model.visual() with torch.enable_grad()
  4. score = vis_out.float().mean()   (post-merger, raster order)
  5. score.backward()
  6. Un-shuffle activation and gradient using reverse_indices
  7. GradCAM = relu( (act * GAP(grad)).sum(-1) )
  8. Reshape to [H_p, W_p], resize to image size, jet-colorize, blend
"""

import numpy as np
import torch
from pathlib import Path
from PIL import Image

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    raise ImportError("Install qwen-vl-utils:  pip install qwen-vl-utils")


# ---------------------------------------------------------------------------
# Pure-numpy jet colormap (same formula as app_lingshu._jet)
# ---------------------------------------------------------------------------
def _jet(x: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


# ---------------------------------------------------------------------------
# Build vision-only processor inputs
# ---------------------------------------------------------------------------
def _build_vision_inputs(model, processor, image: Image.Image):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": "Describe."},
    ]}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, padding=True, return_tensors="pt"
    )
    grid_thw     = inputs.get("image_grid_thw")
    pixel_values = inputs["pixel_values"].to(model.device)
    grid_thw_dev = grid_thw.to(model.device) if grid_thw is not None else None
    return pixel_values, grid_thw_dev, grid_thw


# ---------------------------------------------------------------------------
# Core GradCAM
# ---------------------------------------------------------------------------
def get_gradcam_heatmap(model, processor, image: Image.Image):
    """
    Compute GradCAM heatmap from the last vision encoder block.

    Returns (heatmap_overlay: PIL.Image, method_str: str)
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    pixel_values, grid_thw_dev, grid_thw_cpu = _build_vision_inputs(
        model, processor, image
    )

    T, H_p, W_p = (
        grid_thw_cpu[0].tolist() if grid_thw_cpu is not None else (1, None, None)
    )

    # ── Hook model.visual.merger input ────────────────────────────────────
    # The reverse-un-shuffle (window order → raster order) happens BEFORE
    # the merger in Qwen2.5-VL's forward pass. Hooking the merger's input
    # gives us [N_patches, hidden_size] already in raster order — no
    # window_index un-shuffling needed, and no fragile pre-hook required.
    captured = {}

    def _merger_pre_hook(module, args):
        inp = args[0]           # [N_patches, hidden_size], raster order
        inp.retain_grad()       # keep grad after backward
        captured["act"] = inp

    h_merger = model.visual.merger.register_forward_pre_hook(_merger_pre_hook)

    try:
        with torch.enable_grad():
            vis_out = model.visual(pixel_values, grid_thw=grid_thw_dev)
            score   = vis_out.float().mean()
            score.backward()
    finally:
        h_merger.remove()

    # ── Check hook fired and gradient available ────────────────────────────
    if "act" not in captured:
        torch.cuda.empty_cache()
        return image, "GradCAM: merger hook did not fire"

    if captured["act"].grad is None:
        torch.cuda.empty_cache()
        return image, "GradCAM: no gradient — graph may be detached"

    act  = captured["act"].detach().float().cpu()       # [N, hidden] raster order
    grad = captured["act"].grad.detach().float().cpu()  # [N, hidden] raster order

    # ── GradCAM formula ───────────────────────────────────────────────────
    weights = grad.mean(dim=0)                           # [hidden] — GAP over patches
    cam     = (act * weights.unsqueeze(0)).sum(dim=-1)   # [N]
    cam     = torch.relu(cam).numpy()

    torch.cuda.empty_cache()

    # ── Reshape to 2D spatial grid ────────────────────────────────────────
    N = len(cam)
    if H_p and W_p and int(H_p) * int(W_p) == N:
        grid = cam.reshape(int(H_p), int(W_p)).astype(np.float32)
    else:
        side = max(1, int(N ** 0.5))
        pad  = np.zeros(side * side, dtype=np.float32)
        pad[:N] = cam
        grid = pad.reshape(side, side)

    # ── Normalise, resize, colorize, blend ───────────────────────────────
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)

    img_rgb   = np.array(image, dtype=np.float32) / 255.0
    H_img, W_img = img_rgb.shape[:2]

    grid_pil     = Image.fromarray((grid * 255).astype(np.uint8))
    grid_resized = np.array(
        grid_pil.resize((W_img, H_img), Image.BILINEAR), dtype=np.float32
    ) / 255.0

    heatmap_rgb = _jet(grid_resized)
    alpha       = 0.45
    blended     = (1.0 - alpha) * img_rgb + alpha * heatmap_rgb
    blended     = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    method = (
        f"GradCAM — merger input (raster order, post blocks[31]), "
        f"score=mean(vis_out), {N} patches → {int(H_p) if H_p else '?'}×{int(W_p) if W_p else '?'} grid"
    )
    return Image.fromarray(blended), method


# ---------------------------------------------------------------------------
# Public: GradCAM + diagnosis + GT bounding boxes
# ---------------------------------------------------------------------------
def gradcam_explain_and_diagnose(
    model,
    processor,
    filepath: str,
    bbox_db: dict,
    class_colors: dict,
    draw_bboxes_fn,
    diagnose_fn,
) -> tuple:
    """
    Full pipeline: GradCAM heatmap + diagnosis report + GT bounding boxes.

    Parameters
    ----------
    model, processor : loaded Qwen2.5-VL
    filepath         : from gr.Image(type='filepath')
    bbox_db          : {image_id: [(class_name, x1, y1, x2, y2), ...]}
    class_colors     : {class_name: hex_color}
    draw_bboxes_fn   : (image, image_id) -> (annotated_image, found_classes)
    diagnose_fn      : (image) -> report_str

    Returns
    -------
    (heatmap_with_boxes: PIL.Image, report_md: str)
    """
    if filepath is None:
        return None, "⚠️ Please upload a medical image."

    image    = Image.open(filepath).convert("RGB")
    image_id = Path(filepath).stem

    # Resize to ≤1024px — same constraint as Tab 3
    img_small = image.copy()
    img_small.thumbnail((1024, 1024), Image.LANCZOS)

    # Diagnosis (LLM forward pass, no gradients needed)
    report = diagnose_fn(img_small)

    # GradCAM (vision encoder backward pass)
    heatmap, method = get_gradcam_heatmap(model, processor, img_small)

    # Scale heatmap back to original size so GT bbox coordinates align
    if heatmap.size != image.size:
        heatmap = heatmap.resize(image.size, Image.BILINEAR)

    # Overlay GT bounding boxes
    heatmap, found = draw_bboxes_fn(heatmap, image_id)

    if found:
        gt_note = f"\n\n---\n**Ground truth (CSV):** {', '.join(sorted(found))}"
    else:
        gt_note = (
            "\n\n---\n*No ground truth bounding boxes found for this image. "
            "Upload a VinBigData image whose filename is its image\u00a0ID.*"
        )

    report_md = (
        report
        + "\n\n---\n**Heatmap method:** " + method
        + "\n\n> Red/yellow = high GradCAM saliency | Blue = low saliency"
        + "\n\n> Coloured rectangles = radiologist ground truth bounding boxes"
        + gt_note
    )
    return heatmap, report_md
