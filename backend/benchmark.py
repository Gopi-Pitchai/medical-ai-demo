"""
backend/benchmark.py
--------------------
Inference optimisation benchmark — runs 6 methods against the already-loaded
model in-process. Generator function; yields (status_text, markdown_table).
No UI code here — pure ML / timing logic.
"""

import json
import textwrap
import time

import gradio as gr
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from backend.model import model, processor
from backend.inference import (
    _infer,
    _build_diagnosis_prompt,
    MODALITY_PROMPT,
)

# ---------------------------------------------------------------------------
# Benchmark config
# ---------------------------------------------------------------------------

COMBINED_PROMPT = textwrap.dedent("""\
    You are an expert medical imaging specialist.
    Identify the imaging modality of this image, then provide a complete
    diagnostic report with EXACTLY these sections:

    **Modality:** <detected modality>

    **Findings:**
    (Describe all observable features.)

    **Impression:**
    (Your diagnostic conclusion.)

    **Recommendations:**
    (Suggested next steps.)

    Be precise, professional, and concise.
""")

_BENCH_IMAGE_PATH = "test_images/chest_xray.png"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bench_row(label: str, t: float | None, baseline_t: float | None,
               status: str = "OK", notes: str = "") -> dict:
    return {"label": label,
            "time_s": round(t, 1) if t is not None else None,
            "baseline_t": round(baseline_t, 1) if baseline_t is not None else None,
            "status": status, "notes": notes}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_benchmark(progress=gr.Progress()):
    """
    Generator: yields (status_text, partial_table_md) after every step.
    Requires demo.queue() — enabled in main.py.
    """
    results    = []
    partial_md = "*Running benchmark…*"

    def table_md():
        if not results:
            return partial_md
        lines = [
            "## ⚡ Benchmark Results (live)",
            f"> GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
            "",
            "| Method | Time (s) | vs Baseline | Status |",
            "|--------|----------|-------------|--------|",
        ]
        bt = results[0]["time_s"]
        for r in results:
            t_str  = f"{r['time_s']}s" if r["time_s"] is not None else "—"
            if r["time_s"] and bt:
                ratio  = bt / r["time_s"]
                sp_str = f"{ratio:.2f}× {'faster' if ratio >= 1 else 'slower'}"
            else:
                sp_str = r["status"]
            lines.append(f"| {r['label']} | {t_str} | {sp_str} | {r['status']} |")
        return "\n".join(lines)

    def emit(status):
        return status, table_md()

    # ── Load test image ────────────────────────────────────────────────────
    progress(0/9, desc="Loading test image")
    yield "⏳ Loading test image…", partial_md
    try:
        img_orig = Image.open(_BENCH_IMAGE_PATH).convert("RGB")
    except FileNotFoundError:
        yield "❌ Test image not found", f"❌ `{_BENCH_IMAGE_PATH}` not found."
        return

    img_small = img_orig.copy()
    img_small.thumbnail((1024, 1024), Image.LANCZOS)
    print(f"[BENCH] Image: {img_orig.size} → resized {img_small.size}")

    # ── Warm-up ────────────────────────────────────────────────────────────
    progress(1/9, desc="Warm-up pass")
    yield "⏳ Warm-up pass (short inference to prime GPU caches)…", partial_md
    _infer(img_small, "What is in this image?", max_new_tokens=20)
    print("[BENCH] Warm-up done.")

    # ── BASELINE ───────────────────────────────────────────────────────────
    progress(2/9, desc="BASELINE")
    yield "⏳ BASELINE — 2 calls, 700 tokens, full-size image…", partial_md
    t0 = time.perf_counter()
    raw      = _infer(img_orig, MODALITY_PROMPT, max_new_tokens=20)
    modality = raw.split("\n")[0].strip().strip(".,;:")
    _        = _infer(img_orig, _build_diagnosis_prompt(modality), max_new_tokens=700)
    baseline_t = time.perf_counter() - t0
    print(f"[BENCH] BASELINE: {baseline_t:.1f}s | modality: {modality}")
    results.append(_bench_row("**BASELINE** — 2 calls, 700 tokens", baseline_t, baseline_t,
                              notes="Current behaviour"))
    yield *emit(f"✅ BASELINE done: {baseline_t:.1f}s"),

    # ── M1 — Reduce max_new_tokens ─────────────────────────────────────────
    progress(3/9, desc="M1 – Reduce max_new_tokens")
    yield "⏳ M1 — Reduce max_new_tokens 700→400…", table_md()
    t0 = time.perf_counter()
    raw      = _infer(img_orig, MODALITY_PROMPT, max_new_tokens=20)
    modality = raw.split("\n")[0].strip().strip(".,;:")
    _        = _infer(img_orig, _build_diagnosis_prompt(modality), max_new_tokens=400)
    m1_t = time.perf_counter() - t0
    results.append(_bench_row("**M1** — 400 max_tokens", m1_t, baseline_t,
                              notes="Caps tokens; may truncate long reports"))
    yield *emit(f"✅ M1 done: {m1_t:.1f}s"),

    # ── M2 — Resize image ──────────────────────────────────────────────────
    progress(4/9, desc="M2 – Resize image")
    yield "⏳ M2 — Resize image to ≤1024px…", table_md()
    t0 = time.perf_counter()
    raw      = _infer(img_small, MODALITY_PROMPT, max_new_tokens=20)
    modality = raw.split("\n")[0].strip().strip(".,;:")
    _        = _infer(img_small, _build_diagnosis_prompt(modality), max_new_tokens=700)
    m2_t = time.perf_counter() - t0
    results.append(_bench_row("**M2** — resize ≤1024px", m2_t, baseline_t,
                              notes="Fewer visual tokens to encode"))
    yield *emit(f"✅ M2 done: {m2_t:.1f}s"),

    # ── M3 — Single combined prompt ────────────────────────────────────────
    progress(5/9, desc="M3 – Single combined prompt")
    yield "⏳ M3 — Single combined prompt (1 forward pass)…", table_md()
    t0 = time.perf_counter()
    _  = _infer(img_orig, COMBINED_PROMPT, max_new_tokens=600)
    m3_t = time.perf_counter() - t0
    results.append(_bench_row("**M3** — 1 combined call", m3_t, baseline_t,
                              notes="Removes 2nd forward pass; 600 tokens"))
    yield *emit(f"✅ M3 done: {m3_t:.1f}s"),

    # ── M4 — torch.compile ────────────────────────────────────────────────
    progress(6/9, desc="M4 – torch.compile")
    yield "⏳ M4 — torch.compile(reduce-overhead) — compiling + 2 warmups…", table_md()
    try:
        compiled_model = torch.compile(model, mode="reduce-overhead")

        def _infer_compiled(image, prompt, max_new_tokens=512):
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                               padding=True, return_tensors="pt").to(compiled_model.device)
            with torch.no_grad():
                gen = compiled_model.generate(**inputs, max_new_tokens=max_new_tokens)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
            return processor.batch_decode(trimmed, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0].strip()

        _infer_compiled(img_small, "Describe briefly.", max_new_tokens=20)
        _infer_compiled(img_small, "Describe briefly.", max_new_tokens=20)

        t0 = time.perf_counter()
        raw      = _infer_compiled(img_orig, MODALITY_PROMPT, max_new_tokens=20)
        modality = raw.split("\n")[0].strip().strip(".,;:")
        _        = _infer_compiled(img_orig, _build_diagnosis_prompt(modality), max_new_tokens=700)
        m4_t = time.perf_counter() - t0
        results.append(_bench_row("**M4** — torch.compile", m4_t, baseline_t,
                                  notes="JIT kernel fusion; 2 warmup passes excluded"))
        del compiled_model
        yield *emit(f"✅ M4 done: {m4_t:.1f}s"),
    except Exception as e:
        print(f"[BENCH] M4 FAILED: {e}")
        results.append(_bench_row("**M4** — torch.compile", None, baseline_t,
                                  status="FAILED", notes=str(e)[:120]))
        yield *emit(f"⚠️ M4 failed: {e}"),

    # ── M5 — Flash Attention 2 ────────────────────────────────────────────
    progress(7/9, desc="M5 – Flash Attention 2")
    yield "⏳ M5 — Flash Attention 2 timed pass (active since model load)…", table_md()
    try:
        import flash_attn as _fa
        cfg = getattr(model, "config", None)
        is_flash = getattr(cfg, "_attn_implementation", None) == "flash_attention_2"
        if is_flash:
            t0 = time.perf_counter()
            raw      = _infer(img_orig, MODALITY_PROMPT, max_new_tokens=20)
            modality = raw.split("\n")[0].strip().strip(".,;:")
            _        = _infer(img_orig, _build_diagnosis_prompt(modality), max_new_tokens=700)
            m5_t = time.perf_counter() - t0
            results.append(_bench_row("**M5** — Flash Attention 2", m5_t, baseline_t,
                                      status="ACTIVE",
                                      notes=f"flash_attn {_fa.__version__} active in ALL runs"))
            yield *emit(f"✅ M5 done: {m5_t:.1f}s"),
        else:
            results.append(_bench_row("**M5** — Flash Attention 2", None, baseline_t,
                                      status="INSTALLED — not active",
                                      notes=f"flash_attn {_fa.__version__} installed but not active"))
            yield *emit("⚠️ M5: installed but not active"),
    except ImportError:
        results.append(_bench_row("**M5** — Flash Attention 2", None, baseline_t,
                                  status="NOT INSTALLED",
                                  notes="Install prebuilt wheel for Windows"))
        yield *emit("⚠️ M5: not installed"),

    # ── M6 — bitsandbytes 4-bit ───────────────────────────────────────────
    progress(8/9, desc="M6 – bitsandbytes 4-bit NF4")
    yield "⏳ M6 — bitsandbytes 4-bit NF4 timed pass (active since model load)…", table_md()
    try:
        import bitsandbytes as _bnb  # noqa
        is_4bit = hasattr(model, "is_loaded_in_4bit") and model.is_loaded_in_4bit
        if is_4bit:
            t0 = time.perf_counter()
            raw      = _infer(img_orig, MODALITY_PROMPT, max_new_tokens=20)
            modality = raw.split("\n")[0].strip().strip(".,;:")
            _        = _infer(img_orig, _build_diagnosis_prompt(modality), max_new_tokens=700)
            m6_t = time.perf_counter() - t0
            results.append(_bench_row("**M6** — bitsandbytes 4-bit NF4", m6_t, baseline_t,
                                      status="ACTIVE",
                                      notes=f"bitsandbytes {_bnb.__version__} active in ALL runs"))
            yield *emit(f"✅ M6 done: {m6_t:.1f}s"),
        else:
            results.append(_bench_row("**M6** — bitsandbytes 4-bit NF4", None, baseline_t,
                                      status="AVAILABLE — needs reload",
                                      notes=f"bitsandbytes {_bnb.__version__} installed; model fell back to float16"))
            yield *emit("⚠️ M6: available but not active"),
    except Exception as e:
        results.append(_bench_row("**M6** — bitsandbytes 4-bit NF4", None, baseline_t,
                                  status="UNAVAILABLE", notes=str(e)[:120]))
        yield *emit(f"⚠️ M6 error: {e}"),

    # ── Final report ───────────────────────────────────────────────────────
    progress(9/9, desc="Done!")
    try:
        with open("bench_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    except Exception:
        pass

    final_lines = [
        "## ⚡ Inference Optimisation Benchmark — Final Results",
        f"> **GPU:** {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        f"  |  **Test image:** `{_BENCH_IMAGE_PATH}`",
        "",
        "| Method | Time (s) | vs Baseline | Status | Notes |",
        "|--------|----------|-------------|--------|-------|",
    ]
    bt = results[0]["time_s"] if results else None
    for r in results:
        t_str  = f"{r['time_s']}s" if r["time_s"] is not None else "—"
        if r["time_s"] and bt:
            ratio  = bt / r["time_s"]
            sp_str = f"**{ratio:.2f}×** {'faster' if ratio >= 1 else 'slower'}"
        else:
            sp_str = "—"
        final_lines.append(
            f"| {r['label']} | {t_str} | {sp_str} | {r['status']} | {r.get('notes', '')} |"
        )
    final_lines += ["", "> 📁 Raw results saved to `bench_results.json`"]
    yield "✅ Benchmark complete!", "\n".join(final_lines)
