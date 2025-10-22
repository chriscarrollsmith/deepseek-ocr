from typing import Optional

import modal

app = modal.App("deepseek-ocr-jobs")

HF_CACHE_PATH = "/root/.cache/huggingface"
MODEL_NAME = "deepseek-ai/DeepSeek-OCR"

# Pin conservative versions; avoid flash-attn for simpler builds
inference_image = (
    # CUDA devel base includes nvcc for compiling flash-attn; also bundles torch
    modal.Image.from_registry("pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel")
    .apt_install("git", "build-essential", "cmake", "ninja-build")
    .env({
        "HF_HOME": HF_CACHE_PATH,
        "CUDA_HOME": "/usr/local/cuda",
        "FORCE_CUDA": "1",
        # L4 (sm_89); adjust if running on different GPU arch
        "TORCH_CUDA_ARCH_LIST": "8.9",
    })
    .run_commands(
        "pip install --upgrade pip && pip install transformers==4.46.3 accelerate==1.1.1 safetensors==0.4.5 einops easydict addict pillow==12.0.0"
    )
    .run_commands(
        # Build flash-attn after torch; continue if build fails (we fallback to eager)
        "python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' && pip install --no-build-isolation flash-attn==2.7.3 || true"
    )
)

# Persistent HF cache to avoid re-downloading weights on new containers
hf_cache_volume = modal.Volume.from_name("hf-cache-deepseek", create_if_missing=True)
volumes = {HF_CACHE_PATH: hf_cache_volume}

# Lazy, per-container model cache
_tokenizer = None
_model = None

def _ensure_model_loaded():
    global _tokenizer, _model
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    import torch
    from transformers import AutoModel, AutoTokenizer

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    attn_kwargs = {
        "trust_remote_code": True,
        "use_safetensors": True,
    }
    try:
        import flash_attn  # type: ignore
        attn_kwargs["_attn_implementation"] = "flash_attention_2"
    except Exception:
        # Let transformers choose the best available implementation (e.g., SDPA)
        pass
    _model = AutoModel.from_pretrained(MODEL_NAME, **attn_kwargs)
    # Use GPU bf16 if available
    if torch.cuda.is_available():
        _model = _model.to(torch.bfloat16).cuda()
    _model = _model.eval()
    return _tokenizer, _model


@app.function(gpu="l4", retries=3, volumes=volumes, image=inference_image, timeout=900)
def parse_document(
    document: bytes,
    prompt: Optional[str] = None,
    base_size: int = 1024,
    image_size: int = 1024,
    crop_mode: bool = False,
    auto_size: bool = False,
    mode: Optional[str] = None,  # "base" | "gundam" (overrides sizes if set)
) -> str:
    """
    Args:
        document: Image data (PNG/JPG/WebP) as bytes.
        prompt: Optional prompt override for DeepSeek OCR.
        base_size: DeepSeek infer base_size.
        image_size: DeepSeek infer image_size.
        crop_mode: DeepSeek infer crop_mode.
    Returns:
        Markdown string.
    """
    from tempfile import NamedTemporaryFile, TemporaryDirectory
    import os
    import glob
    import json
    from PIL import Image, ImageOps
    import io

    tokenizer, model = _ensure_model_loaded()

    default_prompt = "<image>\nFree OCR."
    if not prompt:
        prompt = default_prompt
    # Normalize: ensure image token is present
    if not prompt.lstrip().startswith("<image>"):
        prompt = "<image>\n" + prompt

    # Normalize orientation and save as PNG for downstream consumers
    with Image.open(io.BytesIO(document)) as _raw:
        im = ImageOps.exif_transpose(_raw).convert("RGB")
        width, height = im.size
        with NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            im.save(tmp, format="PNG")
            image_path = tmp.name

    # Optionally auto-select sizes based on image dimensions (Native modes only)
    if auto_size:
        max_dim = max(width, height)
        if max_dim <= 640:
            base_size = 640
            image_size = 640
        elif max_dim <= 1024:
            base_size = 1024
            image_size = 1024
        else:
            base_size = 1280
            image_size = 1280

    # Resolution mode overrides
    if mode == "gundam":
        base_size, image_size, crop_mode = 1024, 640, True
    elif mode == "base":
        base_size, image_size, crop_mode = 1024, 1024, False

    # DeepSeek's infer API
    # Note: Depending on upstream changes, return type may vary (str/dict/list).
    with TemporaryDirectory(prefix="deepseek-ocr-") as tmp_out:
        result = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=tmp_out,           # writable temp directory
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            save_results=True,
            test_compress=True,
        )

        # Normalize to markdown string while temp dir is available
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            for key in ("markdown", "md", "text", "output"):
                if key in result and isinstance(result[key], str):
                    return result[key]
            return json.dumps(result, ensure_ascii=False)
        if isinstance(result, (list, tuple)):
            if result and isinstance(result[0], dict):
                for key in ("markdown", "md", "text", "output"):
                    if key in result[0] and isinstance(result[0][key], str):
                        return result[0][key]
            return json.dumps(result, ensure_ascii=False)

        # Fallback: try reading artifacts written by DeepSeek into tmp_out
        candidate_paths = []
        for pattern in ("*.md", "*.txt", "*.json"):
            candidate_paths.extend(glob.glob(os.path.join(tmp_out, pattern)))
        if candidate_paths:
            candidate_paths.sort(key=lambda p: os.path.getsize(p), reverse=True)
            top = candidate_paths[0]
            try:
                with open(top, "r", encoding="utf-8") as fh:
                    return fh.read()
            except Exception:
                pass

        return "" if result is None else str(result)


@app.local_entrypoint()
def main(
    document_filename: Optional[str] = None,
    mode: Optional[str] = None,
    auto_size: bool = False,
    prompt: Optional[str] = None,
):
    """
    Test locally against Modal by running:
        modal run doc_ocr_jobs_deepseek.py --document-filename ./Input-Image-DeepSeek-OCR.webp
    """
    import urllib.request
    from pathlib import Path

    if document_filename is None:
        # demo sample
        document_url = "https://modal-cdn.com/cdnbot/Brandys-walmart-receipt-8g68_a_hk_f9c25fce.webp"
        print(f"running OCR on sample from URL {document_url}")
        request = urllib.request.Request(document_url)
        with urllib.request.urlopen(request) as response:
            image = response.read()
    else:
        p = Path(document_filename)
        if not p.exists():
            raise FileNotFoundError(f"No such file: {p}")
        image = p.read_bytes()
        print(f"running OCR on {p}")

    md = parse_document.remote(image, mode=mode, auto_size=auto_size, prompt=prompt)
    print(md)