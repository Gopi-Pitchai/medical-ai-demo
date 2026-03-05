"""
backend/model.py
----------------
Model loading for Lingshu-7B. Loaded once at import time; shared by all
backend modules and FastAPI endpoints via `from backend.model import model, processor`.
"""

import os
import sys

# Ensure stdout/stderr handle Unicode on Windows (avoids charmap encode errors)
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Reduce CUDA memory fragmentation on Windows WDDM
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")

import torch

# caching_allocator_warmup (transformers 4.57+) tries to pre-allocate a large
# contiguous CUDA block that fails on Windows WDDM. Disable it — load-speed
# optimisation only, no effect on correctness or inference speed.
import transformers.modeling_utils as _tm
_tm.caching_allocator_warmup = lambda *args, **kwargs: None

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

try:
    from qwen_vl_utils import process_vision_info  # noqa — imported by inference.py
except ImportError:
    raise ImportError("Install qwen-vl-utils first:\n  pip install qwen-vl-utils")

MODEL_ID = "lingshu-medical-mllm/Lingshu-7B"


def _load_model():
    has_cuda = torch.cuda.is_available()
    vram_gb  = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
        if has_cuda else 0
    )
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "N/A"

    print(f"[Lingshu] GPU     : {gpu_name}")
    print(f"[Lingshu] VRAM    : {vram_gb:.1f} GB")
    print(f"[Lingshu] CUDA    : {has_cuda}")

    try:
        import flash_attn as _fa
        attn_impl = "flash_attention_2"
        print(f"[Lingshu] FlashAttn: {_fa.__version__} — using flash_attention_2")
    except ImportError:
        attn_impl = "eager"
        print("[Lingshu] FlashAttn: not installed — using eager attention")

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, use_fast=True)

    # Strategy 1: bitsandbytes 4-bit NF4 (~3.5–4 GB VRAM)
    # On ≤4 GB cards, reserve 3 GB for weights and offload overflow to CPU RAM.
    # On ≥6 GB cards, let device_map fill the GPU freely.
    if has_cuda:
        try:
            import bitsandbytes  # noqa
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            gpu_limit = "3GiB" if vram_gb <= 5 else f"{int(vram_gb) - 2}GiB"
            label = f"bitsandbytes 4-bit NF4 + {attn_impl} (GPU cap {gpu_limit})"
            print(f"[Lingshu] Trying  : {label} …")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto",
                max_memory={0: gpu_limit, "cpu": "60GiB"},
                attn_implementation=attn_impl,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print(f"[Lingshu] Mode    : {label} OK")
            model.eval()
            print("[Lingshu] Ready OK\n")
            return model, processor
        except Exception as e:
            print(f"[Lingshu] bitsandbytes 4-bit failed: {e}")
            print("[Lingshu] Falling back to float16 …")

    # Strategy 2: float16, GPU+CPU offload (~5.7 GB GPU)
    if has_cuda:
        label = f"float16 + device_map=auto + {attn_impl}"
        print(f"[Lingshu] Trying  : {label} …")
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16,
                device_map="auto",
                max_memory={0: "6GiB", "cpu": "60GiB"},
                attn_implementation=attn_impl,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print(f"[Lingshu] Mode    : {label} OK")
            model.eval()
            print("[Lingshu] Ready OK\n")
            return model, processor
        except Exception as e:
            print(f"[Lingshu] float16 failed: {e}")
            print("[Lingshu] Falling back to CPU float32 …")

    # Strategy 3: CPU float32 (slow, always works)
    print("[Lingshu] Trying  : CPU float32 …")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    print("[Lingshu] Mode    : CPU float32 OK")
    model.eval()
    print("[Lingshu] Ready OK\n")
    return model, processor


print("[Lingshu] Loading model … (first run downloads ~15 GB, then cached)")
model, processor = _load_model()
