"""
main.py
-------
FastAPI entry point for the Lingshu Medical AI demo.

Endpoints:
  GET  /           → redirects to /ui
  GET  /health     → {"status": "ok", "model_loaded": true}
  POST /api/diagnose  → JSON diagnostic report from an uploaded image
  POST /api/explain   → base64 heatmap image + report
  POST /api/gradcam   → base64 GradCAM heatmap + report

Gradio UI:
  Mounted at /ui — all 4 tabs (Diagnose, Benchmark, Explain, GradCAM)

Run:
  cd demo
  uvicorn main:app --host 0.0.0.0 --port 7860

  Gradio UI  : http://localhost:7860/ui
  API docs   : http://localhost:7860/docs
"""

import base64
import io

import gradio as gr
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from PIL import Image

# Import backend (model loads here — once, shared by all routes and Gradio)
from backend.inference import diagnose
from backend.explain import explain_and_diagnose, run_gradcam

# Import Gradio app
from frontend.ui import demo as gradio_app

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Lingshu Medical AI",
    description=(
        "REST API for Lingshu-7B medical image diagnosis. "
        "Gradio UI available at /ui"
    ),
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/ui")


@app.get("/health")
def health():
    """Quick liveness check — confirms model is loaded."""
    from backend.model import model
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/api/diagnose")
async def api_diagnose(file: UploadFile = File(...)):
    """
    Upload a medical image and receive a structured diagnostic report.

    Returns JSON: {"report": "<markdown text>"}
    """
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    report = diagnose(image)
    return JSONResponse({"report": report})


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.post("/api/explain")
async def api_explain(file: UploadFile = File(...)):
    """
    Upload a medical image and receive an attention heatmap + diagnostic report.

    Returns JSON: {"heatmap_png_b64": "<base64>", "report": "<markdown text>"}
    """
    contents = await file.read()
    # explain_and_diagnose expects a filepath; write to a temp file
    import tempfile, os
    suffix = os.path.splitext(file.filename or "image.png")[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name
    try:
        heatmap, report = explain_and_diagnose(tmp_path)
    finally:
        os.unlink(tmp_path)

    return JSONResponse({
        "heatmap_png_b64": _pil_to_b64(heatmap) if heatmap else None,
        "report": report,
    })


@app.post("/api/gradcam")
async def api_gradcam(file: UploadFile = File(...)):
    """
    Upload a medical image and receive a GradCAM saliency heatmap + diagnostic report.

    Returns JSON: {"heatmap_png_b64": "<base64>", "report": "<markdown text>"}
    """
    contents = await file.read()
    import tempfile, os
    suffix = os.path.splitext(file.filename or "image.png")[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name
    try:
        heatmap, report = run_gradcam(tmp_path)
    finally:
        os.unlink(tmp_path)

    return JSONResponse({
        "heatmap_png_b64": _pil_to_b64(heatmap) if heatmap else None,
        "report": report,
    })


# ---------------------------------------------------------------------------
# Mount Gradio at /ui
# ---------------------------------------------------------------------------

gradio_app.queue()   # required for gr.Progress() streaming in Benchmark tab
app = gr.mount_gradio_app(app, gradio_app, path="/ui")


# ---------------------------------------------------------------------------
# Dev entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
