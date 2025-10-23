from typing import Optional, List, Dict, Any
import logging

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
        "pip install --upgrade pip && pip install transformers==4.46.3 accelerate==1.1.1 safetensors==0.4.5 einops easydict addict pillow==12.0.0 PyMuPDF==1.25.2"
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

# Logger setup
logger = logging.getLogger("deepseek_ocr")
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.WARNING)

def _configure_logger(verbose: bool) -> None:
    global logger
    # Avoid adding multiple handlers across repeated invocations
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)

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
        import importlib
        importlib.import_module("flash_attn")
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


def pdf_to_images(pdf_data: bytes, dpi: int = 300) -> List[bytes]:
    """
    Convert PDF to a list of PNG images (one per page).

    Args:
        pdf_data: PDF file as bytes
        dpi: Resolution for rendering (higher = better quality but larger)

    Returns:
        List of PNG image data as bytes
    """
    import fitz  # PyMuPDF
    import io

    images = []
    pdf = fitz.open(stream=pdf_data, filetype="pdf")

    for page_num in range(pdf.page_count):
        page = pdf[page_num]
        # Render page to pixmap at specified DPI
        mat = fitz.Matrix(dpi / 72, dpi / 72)  # 72 is default DPI
        pix = page.get_pixmap(matrix=mat)
        # Convert to PNG bytes
        img_bytes = pix.tobytes("png")
        images.append(img_bytes)

    pdf.close()
    return images


@app.function(gpu="l4", retries=3, volumes=volumes, image=inference_image, timeout=900)
def parse_document(
    document: bytes,
    prompt: Optional[str] = None,
    base_size: int = 1024,
    image_size: int = 1024,
    crop_mode: bool = False,
    auto_size: bool = False,
    mode: Optional[str] = None,  # "base" | "gundam" (overrides sizes if set)
    verbose: bool = False,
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
    # glob not needed with recursive walk; keep import list minimal
    import json
    from PIL import Image, ImageOps
    import io
    import contextlib

    _configure_logger(verbose)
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
        if verbose:
            print(f"[deepseek-ocr] infer tmp_out: {tmp_out}")
        logger.debug(f"infer tmp_out: {tmp_out}")
        _stdout_buf = io.StringIO()
        _stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(_stdout_buf), contextlib.redirect_stderr(_stderr_buf):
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
        captured_stdout = _stdout_buf.getvalue()
        captured_stderr = _stderr_buf.getvalue()
        if verbose:
            print(f"[deepseek-ocr] captured stdout len={len(captured_stdout)} stderr len={len(captured_stderr)}")
        logger.debug(f"infer result type={type(result).__name__}")

        # Normalize to markdown string while temp dir is available
        if isinstance(result, str):
            logger.debug(f"infer str length={len(result)}")
            return result
        if isinstance(result, dict):
            for key in ("markdown", "md", "text", "output"):
                if key in result and isinstance(result[key], str):
                    logger.debug(f"infer dict contains '{key}' length={len(result[key])}")
                    return result[key]
            return json.dumps(result, ensure_ascii=False)
        if isinstance(result, (list, tuple)):
            if result and isinstance(result[0], dict):
                for key in ("markdown", "md", "text", "output"):
                    if key in result[0] and isinstance(result[0][key], str):
                        logger.debug(f"infer list[0] contains '{key}' length={len(result[0][key])}")
                        return result[0][key]
            return json.dumps(result, ensure_ascii=False)

        # Fallback: search recursively for artifacts written by DeepSeek into tmp_out
        candidate_paths = []
        for root, _, files in os.walk(tmp_out):
            for name in files:
                lower = name.lower()
                if lower.endswith((".md", ".txt", ".json")):
                    candidate_paths.append(os.path.join(root, name))
        if verbose:
            print(f"[deepseek-ocr] discovered artifacts: {len(candidate_paths)}")
        logger.debug(f"discovered artifacts: {len(candidate_paths)}")
        if candidate_paths:
            # Prefer larger files, but prioritize markdown/text extensions over json when sizes are similar
            def sort_key(p: str):
                ext = os.path.splitext(p)[1].lower()
                ext_rank = {".md": 0, ".txt": 1, ".json": 2}.get(ext, 3)
                return (ext_rank, -os.path.getsize(p))
            candidate_paths.sort(key=sort_key)
            top = candidate_paths[0]
            if verbose:
                print(f"[deepseek-ocr] selected artifact: {top} size={os.path.getsize(top)}")
            logger.debug(f"selected artifact: {top} size={os.path.getsize(top)}")
            try:
                if top.lower().endswith(".json"):
                    import json as _json
                    with open(top, "r", encoding="utf-8") as fh:
                        data = _json.load(fh)
                    # Try to extract common text fields
                    if isinstance(data, dict):
                        for key in ("markdown", "md", "text", "output"):
                            val = data.get(key)
                            if isinstance(val, str) and val.strip():
                                if verbose:
                                    print(f"[deepseek-ocr] json artifact contains '{key}' length={len(val)}")
                                logger.debug(f"json artifact contains '{key}' length={len(val)}")
                                return val
                        return _json.dumps(data, ensure_ascii=False)
                    if isinstance(data, list) and data:
                        first = data[0]
                        if isinstance(first, dict):
                            for key in ("markdown", "md", "text", "output"):
                                val = first.get(key)
                                if isinstance(val, str) and val.strip():
                                    if verbose:
                                        print(f"[deepseek-ocr] json list[0] contains '{key}' length={len(val)}")
                                    logger.debug(f"json list[0] contains '{key}' length={len(val)}")
                                    return val
                        return _json.dumps(data, ensure_ascii=False)
                else:
                    with open(top, "r", encoding="utf-8") as fh:
                        content = fh.read()
                        if content:
                            if verbose:
                                print(f"[deepseek-ocr] text artifact length={len(content)}")
                            logger.debug(f"text artifact length={len(content)}")
                            return content
            except Exception:
                pass

        # Final fallback: try to parse OCR text from captured stdout when model result/artifacts are empty
        def _extract_from_stdout(text: str) -> str:
            if not text:
                return ""
            end_idx = text.find("===============save results")
            candidate = text if end_idx == -1 else text[:end_idx]
            # Drop banners and progress lines likely unrelated to OCR
            drop_prefixes = (
                "==========", "Container image", "This container image", "By pulling and using",
                "https://", "/opt/conda/lib/python3", "The attention mask", "Setting `pad_token_id`",
                "The `seen_tokens`", "`get_max_cache()", "BASE:", "NO PATCHES", "image:", "other:",
            )
            stats_prefixes = (
                "image size:", "valid image tokens:", "output texts tokens", "compression ratio:",
            )
            lines = []
            for ln in candidate.splitlines():
                s = ln.strip()
                if not s:
                    lines.append(ln)
                    continue
                if any(s.startswith(p) for p in drop_prefixes):
                    continue
                if any(s.lower().startswith(p) for p in stats_prefixes):
                    continue
                if s.endswith("it/s]"):
                    continue
                lines.append(ln)
            return "\n".join(lines).strip()

        fallback = "" if result is None else str(result)
        if not fallback.strip():
            stdout_text = _extract_from_stdout(captured_stdout)
            if verbose:
                print(f"[deepseek-ocr] stdout-derived length={len(stdout_text)}")
            if stdout_text.strip():
                return stdout_text
        return fallback


@app.function(gpu="l4", retries=3, volumes=volumes, image=inference_image, timeout=1800)
def parse_pdf(
    pdf_document: bytes,
    prompt: Optional[str] = None,
    base_size: int = 1024,
    image_size: int = 1024,
    crop_mode: bool = False,
    auto_size: bool = False,
    mode: Optional[str] = None,
    dpi: int = 300,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Process a PDF document and return OCR results for each page.

    Args:
        pdf_document: PDF file as bytes.
        prompt: Optional prompt override for DeepSeek OCR.
        base_size: DeepSeek infer base_size.
        image_size: DeepSeek infer image_size.
        crop_mode: DeepSeek infer crop_mode.
        auto_size: Auto-select sizes based on dimensions.
        mode: "base" | "gundam" (overrides sizes if set).
        dpi: Resolution for PDF rendering (default 300).

    Returns:
        Dict with:
            - success: bool
            - total_pages: int
            - results: List of dicts with {page: int, success: bool, result: str, error: Optional[str]}
    """
    _configure_logger(verbose)
    # Convert PDF to images
    try:
        images = pdf_to_images(pdf_document, dpi=dpi)
    except Exception as e:
        return {
            "success": False,
            "total_pages": 0,
            "results": [{"page": 0, "success": False, "error": f"PDF conversion failed: {str(e)}"}],
        }

    if not images:
        return {
            "success": False,
            "total_pages": 0,
            "results": [{"page": 0, "success": False, "error": "No pages extracted from PDF"}],
        }

    # Process each page
    results = []
    for page_num, image_data in enumerate(images, start=1):
        try:
            # Call parse_document for each page using .local() since we're in a Modal function
            result = parse_document.local(
                document=image_data,
                prompt=prompt,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                auto_size=auto_size,
                mode=mode,
                verbose=verbose,
            )
            results.append({
                "page": page_num,
                "success": True,
                "result": result,
            })
        except Exception as e:
            results.append({
                "page": page_num,
                "success": False,
                "error": f"Page {page_num} processing failed: {str(e)}",
            })

    return {
        "success": True,
        "total_pages": len(images),
        "results": results,
    }


@app.function(gpu="l4", retries=3, volumes=volumes, image=inference_image, timeout=3600)
def parse_batch(
    documents: List[Dict[str, Any]],
    prompt: Optional[str] = None,
    base_size: int = 1024,
    image_size: int = 1024,
    crop_mode: bool = False,
    auto_size: bool = False,
    mode: Optional[str] = None,
    dpi: int = 300,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """
    Process multiple documents (images and/or PDFs) in batch.

    Args:
        documents: List of dicts with {"filename": str, "data": bytes, "is_pdf": bool}
        prompt: Optional prompt override for DeepSeek OCR.
        base_size: DeepSeek infer base_size.
        image_size: DeepSeek infer image_size.
        crop_mode: DeepSeek infer crop_mode.
        auto_size: Auto-select sizes based on dimensions.
        mode: "base" | "gundam" (overrides sizes if set).
        dpi: Resolution for PDF rendering (default 300).

    Returns:
        List of dicts with:
            - filename: str
            - is_pdf: bool
            - result: str (for images) or dict (for PDFs with page results)
            - success: bool
            - error: Optional[str]
    """
    _configure_logger(verbose)
    results = []

    for doc in documents:
        filename = doc.get("filename", "unknown")
        data = doc.get("data")
        is_pdf = doc.get("is_pdf", False)

        try:
            if is_pdf:
                # Process as PDF using .local() since we're in a Modal function
                pdf_result = parse_pdf.local(
                    pdf_document=data,
                    prompt=prompt,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    auto_size=auto_size,
                    mode=mode,
                    dpi=dpi,
                    verbose=verbose,
                )
                results.append({
                    "filename": filename,
                    "is_pdf": True,
                    "result": pdf_result,
                    "success": pdf_result.get("success", False),
                })
            else:
                # Process as image using .local() since we're in a Modal function
                result = parse_document.local(
                    document=data,
                    prompt=prompt,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    auto_size=auto_size,
                    mode=mode,
                    verbose=verbose,
                )
                results.append({
                    "filename": filename,
                    "is_pdf": False,
                    "result": result,
                    "success": True,
                })
        except Exception as e:
            results.append({
                "filename": filename,
                "is_pdf": is_pdf,
                "error": str(e),
                "success": False,
            })

    return results


@app.local_entrypoint()
def main(
    document_filename: Optional[str] = None,
    mode: Optional[str] = None,
    auto_size: bool = False,
    prompt: Optional[str] = None,
    pdf: bool = False,
    dpi: int = 300,
    batch: bool = False,
    output: Optional[str] = None,
    verbose: bool = False,
):
    """
    Test locally against Modal by running:
        # Single image:
        modal run main.py --document-filename ./sample.webp --output ./out.md

        # PDF (processes all pages):
        # write combined Markdown to a file
        modal run main.py --document-filename ./doc.pdf --pdf --output ./doc.md
        # or write results into a directory (filename inferred)
        modal run main.py --document-filename ./doc.pdf --pdf --output ./outputs/

        # Batch processing (multiple files):
        # requires --output to be a directory
        modal run main.py --batch --document-filename file1.png --document-filename file2.pdf --output ./batch_outputs/
    """
    import urllib.request
    from pathlib import Path
    from typing import Tuple
    
    def _is_dir_like(path: Path, raw: Optional[str]) -> bool:
        """Heuristic: treat as directory if it exists as dir or the raw ends with a slash."""
        if path.exists() and path.is_dir():
            return True
        if raw is None:
            return False
        return raw.endswith(("/", "\\"))

    def _resolve_single_output_path(
        out: Optional[str],
        fallback_stem: str,
    ) -> Tuple[Optional[Path], bool]:
        """Return (path, is_directory_destination) for single artifact writes.
        If out is None, returns (None, False).
        If out is dir-like, returns dir/fallback_stem.md.
        If out is file-like, returns file path.
        """
        if out is None:
            return None, False
        out_path = Path(out)
        if _is_dir_like(out_path, out):
            out_path.mkdir(parents=True, exist_ok=True)
            return out_path / f"{fallback_stem}.md", True
        # ensure parent exists for file-like
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path, False

    def _write_text(content: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    _configure_logger(verbose)

    if batch:
        # Batch mode: process multiple files
        if not document_filename:
            print("Error: --batch requires at least one --document-filename")
            return

        # Support multiple filenames (Modal CLI will pass as list if repeated)
        filenames = [document_filename] if isinstance(document_filename, str) else document_filename
        documents = []

        for fname in filenames:
            p = Path(fname)
            if not p.exists():
                print(f"Warning: File not found: {fname}")
                continue

            data = p.read_bytes()
            is_pdf = fname.lower().endswith('.pdf')
            documents.append({
                "filename": fname,
                "data": data,
                "is_pdf": is_pdf,
            })

        print(f"Processing {len(documents)} documents in batch mode...")
        # For batch writes, output (if provided) must be a directory
        out_dir: Optional[Path] = None
        if output is not None:
            out_dir = Path(output)
            if not _is_dir_like(out_dir, output):
                print("Error: --batch requires --output to be a directory (e.g., ./out_dir/)")
                return
            out_dir.mkdir(parents=True, exist_ok=True)
        results = parse_batch.remote(
            documents=documents,
            mode=mode,
            auto_size=auto_size,
            prompt=prompt,
            dpi=dpi,
            verbose=verbose,
        )

        for result in results:
            filename = result['filename']
            is_pdf = result['is_pdf']
            success = result['success']
            stem = Path(filename).stem

            if out_dir is not None:
                # Write to files in the output directory
                if success:
                    if is_pdf:
                        pdf_result = result['result']
                        # combine into a single markdown per PDF
                        sections = [f"# {filename}", f"Total pages: {pdf_result['total_pages']}", ""]
                        for page_result in pdf_result['results']:
                            page_num = page_result['page']
                            sections.append(f"## Page {page_num}")
                            if page_result['success']:
                                sections.append(str(page_result['result']))
                            else:
                                sections.append(f"Error: {page_result.get('error', 'Unknown error')}")
                            sections.append("")
                        combined = "\n".join(sections)
                        dest = out_dir / f"{stem}.md"
                        _write_text(combined, dest)
                        print(f"Wrote {dest}")
                    else:
                        dest = out_dir / f"{stem}.md"
                        _write_text(str(result['result']), dest)
                        print(f"Wrote {dest}")
                else:
                    dest = out_dir / f"{stem}.error.txt"
                    _write_text(f"Error: {result.get('error', 'Unknown error')}", dest)
                    print(f"Wrote {dest}")
            else:
                # No output dir: keep printing to stdout
                print(f"\n{'='*60}")
                print(f"File: {filename}")
                print(f"Type: {'PDF' if is_pdf else 'Image'}")
                print(f"Success: {success}")
                if success:
                    if is_pdf:
                        pdf_result = result['result']
                        print(f"Total pages: {pdf_result['total_pages']}")
                        for page_result in pdf_result['results']:
                            print(f"\n--- Page {page_result['page']} ---")
                            if page_result['success']:
                                print(page_result['result'])
                            else:
                                print(f"Error: {page_result.get('error', 'Unknown error')}")
                    else:
                        print(result['result'])
                else:
                    print(f"Error: {result.get('error', 'Unknown error')}")

    elif pdf:
        # PDF mode: process multi-page PDF
        if not document_filename:
            print("Error: --pdf requires --document-filename")
            return

        p = Path(document_filename)
        if not p.exists():
            raise FileNotFoundError(f"No such file: {p}")

        print(f"Processing PDF: {p}")
        pdf_data = p.read_bytes()

        result = parse_pdf.remote(
            pdf_document=pdf_data,
            mode=mode,
            auto_size=auto_size,
            prompt=prompt,
            dpi=dpi,
            verbose=verbose,
        )
        out_path, dir_like = _resolve_single_output_path(output, Path(document_filename).stem)
        if out_path is not None:
            # Write combined markdown
            sections = [f"# {Path(document_filename).name}", f"Total pages: {result['total_pages']}", f"Success: {result['success']}", ""]
            for page_result in result['results']:
                sections.append(f"## Page {page_result['page']}")
                if page_result['success']:
                    sections.append(str(page_result['result']))
                else:
                    sections.append(f"Error: {page_result.get('error', 'Unknown error')}")
                sections.append("")
            combined = "\n".join(sections)
            _write_text(combined, out_path)
            print(f"Wrote {out_path}")
        else:
            print(f"\nTotal pages: {result['total_pages']}")
            print(f"Success: {result['success']}")
            for page_result in result['results']:
                print(f"\n{'='*60}")
                print(f"Page {page_result['page']}")
                print('='*60)
                if page_result['success']:
                    print(page_result['result'])
                else:
                    print(f"Error: {page_result.get('error', 'Unknown error')}")

    else:
        # Single image mode (original behavior)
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

        md = parse_document.remote(image, mode=mode, auto_size=auto_size, prompt=prompt, verbose=verbose)
        # Determine output destination
        fallback_stem = Path(document_filename).stem if document_filename else "output"
        out_path, dir_like = _resolve_single_output_path(output, fallback_stem)
        if out_path is not None:
            _write_text(str(md), out_path)
            print(f"Wrote {out_path}")
        else:
            print(md)