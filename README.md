# Medical AI — Demo

AI-powered medical image diagnosis using **Lingshu-7B** (Qwen2.5-VL backbone).
Upload any medical image → AI identifies the modality → delivers a structured diagnostic report.

---

## Features

| Tab | What it does |
|-----|-------------|
| 🩺 **Diagnose** | Auto-detects modality, returns Findings / Impression / Recommendations |
| ⚡ **Benchmark** | Runs 6 inference optimisation methods on the loaded model |
| 🔍 **Explain** | Attention heatmap overlay + radiologist ground-truth bounding boxes |
| 🔬 **GradCAM** | Gradient-weighted saliency map from the last vision encoder block |

Supported modalities: X-Ray, CT Scan, MRI, Ultrasound, Histopathology, Dermoscopy, Fundus, OCT, Endoscopy, PET Scan, and more.

---

## Project Structure

```
├── main.py                  ← FastAPI entry point; Gradio UI mounted at /ui
├── backend/
│   ├── model.py             ← Model loading (4-bit NF4 + flash_attention_2)
│   ├── inference.py         ← Inference pipeline & diagnosis logic
│   ├── explain.py           ← Attention heatmap, GradCAM wrapper, bbox overlay
│   └── benchmark.py         ← 6-method inference benchmark
├── frontend/
│   └── ui.py                ← Gradio Blocks UI (layout, CSS, callbacks)
├── gradcam_explainer.py     ← GradCAM saliency computation
├── requirements.txt         ← Python dependencies
└── test_images/
    └── chest_xray.png       ← Sample image for testing
```

---

## Requirements

- Python 3.12
- NVIDIA GPU with 8 GB VRAM (CUDA 12.4)
- ~15 GB disk space for model weights (auto-downloaded from HuggingFace on first run)

---

## Installation

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / Mac

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# (Optional) Install flash-attention for faster inference — Windows prebuilt wheel
pip install "https://huggingface.co/lldacing/flash-attention-windows-wheel/resolve/main/flash_attn-2.7.4%2Bcu124torch2.6.0cxx11abiFALSE-cp312-cp312-win_amd64.whl"
```

---

## Run

From the **parent directory** of this folder:

```bash
python demo/main.py
```

Then open your browser:

| URL | Description |
|-----|-------------|
| `http://localhost:7860/ui` | Gradio UI — all 4 tabs |
| `http://localhost:7860/docs` | REST API — Swagger UI |
| `http://localhost:7860/health` | Liveness check |

---

## REST API

| Method | Endpoint | Input | Output |
|--------|----------|-------|--------|
| `GET` | `/health` | — | `{"status": "ok", "model_loaded": true}` |
| `POST` | `/api/diagnose` | image file | `{"report": "<markdown>"}` |
| `POST` | `/api/explain` | image file | `{"heatmap_png_b64": "...", "report": "..."}` |
| `POST` | `/api/gradcam` | image file | `{"heatmap_png_b64": "...", "report": "..."}` |

---

## Model

**[lingshu-medical-mllm/Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B)**
Loaded with bitsandbytes 4-bit NF4 quantisation (~3.5–4 GB VRAM).
Falls back to float16 → CPU float32 if GPU/quantisation is unavailable.

> ⚠️ **Research use only.** AI-generated reports are not a substitute for professional medical advice. Always consult a qualified healthcare professional.
