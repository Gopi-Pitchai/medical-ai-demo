"""
backend/inference.py
--------------------
Core inference helpers and the two-phase diagnosis pipeline.
No UI code here — pure ML logic.
"""

import textwrap

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from backend.model import model, processor


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

MODALITY_PROMPT = textwrap.dedent("""\
    You are an expert medical imaging specialist.
    Look at this image and identify the imaging modality.
    Reply with ONLY the modality name, e.g.:
    X-Ray, CT Scan, MRI, Ultrasound, Histopathology, Dermoscopy,
    Fundus Photography, OCT, Endoscopy, PET Scan, or Digital Photograph.
    Do NOT include any explanation.
""")


def _build_diagnosis_prompt(modality: str) -> str:
    return textwrap.dedent(f"""\
        You are an expert {modality} specialist.
        Analyse this {modality} image and provide a structured medical report
        with EXACTLY these four sections:

        **Modality:** {modality}

        **Findings:**
        (Describe all observable features — anatomy, abnormalities, measurements, etc.)

        **Impression:**
        (Your diagnostic conclusion.)

        **Recommendations:**
        (Suggested next steps — further imaging, referral, treatment, or follow-up.)

        Be precise, professional, and concise.
    """)


# ---------------------------------------------------------------------------
# Low-level inference worker
# ---------------------------------------------------------------------------

def _infer(image: Image.Image, prompt: str, max_new_tokens: int = 512) -> str:
    """Run one forward pass through Lingshu-7B and return the decoded text."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    trimmed = [
        out[len(inp):]
        for inp, out in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def diagnose(image: Image.Image) -> str:
    """Two-phase pipeline: auto-detect modality → structured diagnosis."""
    if image is None:
        return "⚠️ Please upload a medical image to begin analysis."

    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize large images to ≤1024px to keep visual token count manageable
    image = image.copy()
    image.thumbnail((1024, 1024), Image.LANCZOS)

    # Phase 1 — modality detection
    raw_modality = _infer(image, MODALITY_PROMPT, max_new_tokens=20)
    modality = raw_modality.split("\n")[0].strip().strip(".,;:")

    # Phase 2 — structured diagnosis
    report = _infer(
        image,
        _build_diagnosis_prompt(modality),
        max_new_tokens=700,
    )
    return report
