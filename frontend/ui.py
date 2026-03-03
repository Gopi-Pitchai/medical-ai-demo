"""
frontend/ui.py
--------------
Gradio UI — layout, styling, and callback wiring only.
No ML logic here; all inference is delegated to backend modules.

Exports: `demo` (gr.Blocks) — mounted at /ui by main.py.
"""

import gradio as gr

from backend.inference import diagnose
from backend.explain import explain_and_diagnose, run_gradcam
from backend.benchmark import run_benchmark

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

body, .gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: #f0f4f8 !important;
    color: #1e293b !important;
}

/* ── App shell ─────────────────────────────────────────────────────── */
.app { max-width: 1100px; margin: 0 auto; padding: 0 1rem 2rem; }

/* ── Header ────────────────────────────────────────────────────────── */
#hdr {
    text-align: center;
    padding: 2.8rem 1rem 1.8rem;
}
#hdr h1 {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(130deg, #0ea5e9 0%, #6366f1 55%, #a855f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem;
    letter-spacing: -0.5px;
}
#hdr p { color: #475569; font-size: 1rem; margin: 0; }

/* ── Cards ─────────────────────────────────────────────────────────── */
.card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 18px !important;
    padding: 1.4rem !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06) !important;
}

/* ── Labels and markdown text ───────────────────────────────────────── */
label, .label-wrap span, p, li, td, th, h1, h2, h3, h4 {
    color: #1e293b !important;
}

/* ── Upload zone ────────────────────────────────────────────────────── */
#upbox .wrap {
    border: 2px dashed rgba(14,165,233,0.4) !important;
    border-radius: 14px !important;
    background: rgba(14,165,233,0.04) !important;
    min-height: 310px;
    transition: border-color 0.2s, background 0.2s;
}
#upbox .wrap:hover {
    border-color: rgba(14,165,233,0.8) !important;
    background: rgba(14,165,233,0.08) !important;
}

/* ── Analyse / Run button ───────────────────────────────────────────── */
#go-btn, button.primary {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    border: none !important;
    border-radius: 11px !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #fff !important;
    padding: 0.8rem 0 !important;
    width: 100% !important;
    transition: opacity 0.2s, transform 0.15s;
    box-shadow: 0 4px 20px rgba(14,165,233,0.3);
}
#go-btn:hover, button.primary:hover { opacity: 0.88; transform: translateY(-1px); }

/* ── Report / output markdown ───────────────────────────────────────── */
#report .prose, .prose {
    background: transparent !important;
    font-size: 0.96rem;
    line-height: 1.8;
    color: #1e293b !important;
}

/* ── Footer disclaimer ──────────────────────────────────────────────── */
#foot {
    text-align: center;
    color: #64748b;
    font-size: 0.78rem;
    padding: 1rem 0 0.5rem;
    border-top: 1px solid #e2e8f0;
    margin-top: 1.5rem;
}

/* ── Badge strip ────────────────────────────────────────────────────── */
#badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
    margin: 0.6rem 0 0;
}
.badge {
    background: #e0f2fe;
    border: 1px solid #bae6fd;
    border-radius: 999px;
    font-size: 0.72rem;
    padding: 0.2rem 0.7rem;
    color: #0369a1;
}

/* ── Tabs ───────────────────────────────────────────────────────────── */
.tab-nav button {
    color: #475569 !important;
    font-weight: 500 !important;
}
.tab-nav button.selected {
    color: #0ea5e9 !important;
    border-bottom: 2px solid #0ea5e9 !important;
}

/* ── Inputs, textareas, dropdowns ───────────────────────────────────── */
input, textarea, select, .block {
    background: #f8fafc !important;
    color: #1e293b !important;
    border-color: #e2e8f0 !important;
}
"""

# ---------------------------------------------------------------------------
# Gradio Blocks UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Medical AI") as demo:

    gr.HTML(f"<style>{CSS}</style>")

    gr.HTML("""
    <div id="hdr">
        <h1>🩻 Medical AI</h1>
        <p>Upload any medical image — the AI identifies the modality and delivers a structured diagnosis</p>
        <div id="badges">
            <span class="badge">X-Ray</span><span class="badge">CT Scan</span>
            <span class="badge">MRI</span><span class="badge">Ultrasound</span>
            <span class="badge">Histopathology</span><span class="badge">Dermoscopy</span>
            <span class="badge">Fundus</span><span class="badge">OCT</span>
            <span class="badge">Endoscopy</span><span class="badge">PET Scan</span>
            <span class="badge">+ more</span>
        </div>
    </div>
    """)

    with gr.Tabs():

        # ── Tab 1: Diagnose ────────────────────────────────────────────────
        with gr.TabItem("🩺 Diagnose"):
            with gr.Row(equal_height=True):

                with gr.Column(scale=1, elem_classes="card"):
                    gr.Markdown("### 📤 Upload Image")
                    img_in = gr.Image(
                        type="pil",
                        label="Drop your medical image here",
                        elem_id="upbox",
                        height=310,
                    )
                    go_btn = gr.Button("🔬  Analyse Image", elem_id="go-btn", variant="primary")

                with gr.Column(scale=1, elem_classes="card"):
                    gr.Markdown("### 📋 Diagnostic Report")
                    report_out = gr.Markdown(
                        value=(
                            "*Upload a medical image and click **Analyse Image**.*\n\n"
                            "The AI will:\n"
                            "1. Identify the imaging modality\n"
                            "2. Report **Findings**\n"
                            "3. Provide an **Impression**\n"
                            "4. Suggest **Recommendations**"
                        ),
                        elem_id="report",
                    )

            gr.HTML("""
            <div id="foot">
                ⚠️ <strong>Research use only.</strong>
                This AI-generated report is not a substitute for professional medical advice,
                diagnosis, or treatment. Always consult a qualified healthcare professional.
            </div>
            """)

            go_btn.click(
                fn=diagnose,
                inputs=[img_in],
                outputs=[report_out],
                api_name="diagnose",
            )

        # ── Tab 2: Benchmark ───────────────────────────────────────────────
        with gr.TabItem("⚡ Benchmark"):
            gr.Markdown("""
            ### ⚡ Inference Optimisation Benchmark

            Tests 6 speed-improvement methods using the **already-loaded model** in-process.
            Uses `test_images/chest_xray.png` as the test image.

            **Methods tested:**
            | # | Method | What changes |
            |---|--------|--------------|
            | Baseline | 2 calls, 700 max_tokens, full-size | Current behaviour |
            | M1 | Reduce max_new_tokens | 700 → 400 |
            | M2 | Resize image | ≤1024px before encoding |
            | M3 | Single combined prompt | 1 forward pass instead of 2 |
            | M4 | torch.compile() | JIT kernel fusion |
            | M5 | Flash Attention 2 | Fused attention (requires reinstall) |
            | M6 | bitsandbytes 4-bit NF4 | 4-bit quantization (requires reinstall) |

            > ⚠️ **M5 and M6** report their install/availability status only.

            > ⏱️ Expect **5–15 min total**.
            """)

            bench_btn = gr.Button("▶  Run Full Benchmark", variant="primary")
            bench_status = gr.Textbox(
                label="📍 Current Step",
                value="",
                interactive=False,
                max_lines=2,
            )
            bench_out = gr.Markdown(
                value="*Click ▶ Run Full Benchmark to start. Results appear here when done (5–15 min).*"
            )

            bench_btn.click(
                fn=run_benchmark,
                inputs=[],
                outputs=[bench_status, bench_out],
                api_name="benchmark",
            )

        # ── Tab 3: Explain ─────────────────────────────────────────────────
        with gr.TabItem("🔍 Explain"):
            gr.Markdown("""
            ### 🔍 Attention-Based Explanation + Ground Truth

            Runs the diagnosis **and** shows where the model focused in the image.

            - **Heatmap** (red/yellow = high attention, blue = low attention) — built from
              attention weights in the last vision encoder block (16 heads averaged).
            - **Coloured rectangles** — radiologist ground truth bounding boxes from the
              VinBigData train.csv. Drawn automatically if the uploaded filename matches
              a VinBigData image ID (e.g. `9a5094b2563a1ef3ff50dc5c7ff71345.png`).

            > ⏱️ Slightly slower than Diagnose tab — runs vision encoder twice.
            """)

            with gr.Row(equal_height=True):

                with gr.Column(scale=1, elem_classes="card"):
                    gr.Markdown("### 📤 Upload Image")
                    img_in_exp = gr.Image(
                        type="filepath",
                        label="Drop your medical image here (use VinBigData filename for GT boxes)",
                        elem_id="upbox",
                        height=310,
                    )
                    exp_btn = gr.Button(
                        "🔍  Analyse & Explain",
                        elem_id="go-btn",
                        variant="primary",
                    )

                with gr.Column(scale=1, elem_classes="card"):
                    gr.Markdown("### 🗺️ Attention Heatmap")
                    heatmap_out = gr.Image(
                        label="Vision attention overlay (red = model focus)",
                        height=310,
                    )

            with gr.Row():
                with gr.Column(elem_classes="card"):
                    gr.Markdown("### 📋 Diagnostic Report")
                    report_out_exp = gr.Markdown(
                        value=(
                            "*Upload a medical image and click **Analyse & Explain**.*\n\n"
                            "The heatmap shows which image regions the vision encoder "
                            "attended to most strongly."
                        )
                    )

            gr.HTML("""
            <div id="foot">
                ⚠️ <strong>Research use only.</strong>
                Attention maps indicate model focus, not clinical ground truth.
                Always consult a qualified healthcare professional.
            </div>
            """)

            exp_btn.click(
                fn=explain_and_diagnose,
                inputs=[img_in_exp],
                outputs=[heatmap_out, report_out_exp],
                api_name="explain",
            )

        # ── Tab 4: GradCAM ─────────────────────────────────────────────────
        with gr.TabItem("🔬 GradCAM"):
            gr.Markdown("""
            ### 🔬 GradCAM Explanation + Ground Truth

            Gradient-weighted Class Activation Map from the **last vision encoder block**.

            - **Heatmap** (red/yellow = high saliency) — computed from gradients of the
              mean vision encoder output w.r.t. block[31] activations.
            - **vs. Tab 3 Attention**: GradCAM shows which regions *most changed the output*
              (gradient-based), not just where attention peaked. Often sharper localisation.
            - **Coloured rectangles** — radiologist GT bounding boxes from VinBigData CSV.

            > ⏱️ One backward pass through the vision encoder only — LLM not involved.
            """)

            with gr.Row(equal_height=True):
                with gr.Column(scale=1, elem_classes="card"):
                    gr.Markdown("### 📤 Upload Image")
                    img_in_gc = gr.Image(
                        type="filepath",
                        label="Drop your medical image here (use VinBigData filename for GT boxes)",
                        elem_id="upbox",
                        height=310,
                    )
                    gc_btn = gr.Button(
                        "🔬  Analyse & GradCAM",
                        elem_id="go-btn",
                        variant="primary",
                    )

                with gr.Column(scale=1, elem_classes="card"):
                    gr.Markdown("### 🗺️ GradCAM Heatmap")
                    gc_heatmap_out = gr.Image(
                        label="GradCAM saliency overlay (red = high gradient influence)",
                        height=310,
                    )

            with gr.Row():
                with gr.Column(elem_classes="card"):
                    gr.Markdown("### 📋 Diagnostic Report")
                    gc_report_out = gr.Markdown(
                        value=(
                            "*Upload a medical image and click **Analyse & GradCAM**.*\n\n"
                            "The heatmap shows gradient-weighted activation from the last "
                            "vision encoder block (GradCAM)."
                        )
                    )

            gr.HTML("""
            <div id="foot">
                ⚠️ <strong>Research use only.</strong>
                GradCAM saliency maps indicate model sensitivity, not clinical ground truth.
                Always consult a qualified healthcare professional.
            </div>
            """)

            gc_btn.click(
                fn=run_gradcam,
                inputs=[img_in_gc],
                outputs=[gc_heatmap_out, gc_report_out],
                api_name="gradcam",
            )
