from typing import Optional, List, Dict, Any, cast
from pathlib import PurePosixPath
import logging
import atexit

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
        "pip install --upgrade pip && pip install pillow==12.0.0 PyMuPDF==1.25.2 && pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly"
    )
)

# Persistent HF cache to avoid re-downloading weights on new containers
hf_cache_volume = modal.Volume.from_name("hf-cache-deepseek", create_if_missing=True)
volumes: Dict[str | PurePosixPath, Any] = {HF_CACHE_PATH: hf_cache_volume}

# Lazy, per-container vLLM instance
_llm = None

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
    # Suppress noisy vLLM engine shutdown errors
    logging.getLogger("vllm").setLevel(logging.CRITICAL)

def _ensure_model_loaded():
    global _llm
    if _llm is not None:
        return _llm

    from vllm import LLM
    from vllm.model_executor.models.deepseek_ocr import (
        NGramPerReqLogitsProcessor,
    )

    _llm = LLM(
        model=MODEL_NAME,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        logits_processors=[NGramPerReqLogitsProcessor],
    )
    return _llm


def _shutdown_llm():
    """Cleanly shutdown the vLLM engine to avoid the 'died unexpectedly' error."""
    global _llm
    if _llm is not None:
        try:
            cast(Any, _llm).shutdown()
        except Exception:
            # Ignore errors during shutdown - this is cleanup
            pass
        _llm = None


# Register shutdown handler
atexit.register(_shutdown_llm)


def pdf_to_images(pdf_data: bytes, dpi: int = 300) -> List[bytes]:
    """
    Convert PDF to a list of PNG images (one per page).

    Args:
        pdf_data: PDF file as bytes
        dpi: Resolution for rendering (higher = better quality but larger)

    Returns:
        List of PNG image data as bytes
    """
    import pymupdf  # type: ignore[import-untyped]

    images = []
    pdf = pymupdf.open(stream=pdf_data, filetype="pdf")

    for page_num in range(pdf.page_count):
        page = pdf[page_num]
        # Render page to pixmap at specified DPI
        mat = pymupdf.Matrix(dpi / 72, dpi / 72)  # 72 is default DPI
        pix = page.get_pixmap(matrix=mat)  # type: ignore[call-arg]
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
    manage_engine: bool = False,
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
    from PIL import Image, ImageOps
    import io
    from vllm import SamplingParams

    _configure_logger(verbose)
    llm = _ensure_model_loaded()

    default_prompt = "<image>\nFree OCR."
    if not prompt:
        prompt = default_prompt
    if not prompt.lstrip().startswith("<image>"):
        prompt = "<image>\n" + prompt

    # Normalize orientation and convert to RGB
    with Image.open(io.BytesIO(document)) as _raw:
        im = ImageOps.exif_transpose(_raw).convert("RGB")

    model_input = [{
        "prompt": prompt,
        "multi_modal_data": {"image": im},
    }]

    sampling_param = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
        # ngram logit processor args
        extra_args=dict(
            ngram_size=30,
            window_size=90,
            whitelist_token_ids={128821, 128822},  # whitelist: <td>, </td>
        ),
        skip_special_tokens=False,
    )

    llm_any: Any = llm
    outputs = llm_any.generate(model_input, sampling_param)
    result_text = outputs[0].outputs[0].text
    if manage_engine:
        _shutdown_llm()
    return result_text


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
    manage_engine: bool = False,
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
                manage_engine=False,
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

    output_payload = {
        "success": True,
        "total_pages": len(images),
        "results": results,
    }
    if manage_engine:
        _shutdown_llm()
    return output_payload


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
    manage_engine: bool = False,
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
        filename = str(doc.get("filename", "unknown"))
        data_any = doc.get("data")
        if not isinstance(data_any, (bytes, bytearray)):
            raise TypeError(f"Document '{filename}' has invalid data type; expected bytes")
        data_bytes = bytes(data_any)
        is_pdf = bool(doc.get("is_pdf", False))

        try:
            if is_pdf:
                # Process as PDF using .local() since we're in a Modal function
                pdf_result = parse_pdf.local(
                    pdf_document=data_bytes,
                    prompt=prompt,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    auto_size=auto_size,
                    mode=mode,
                    dpi=dpi,
                    manage_engine=False,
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
                    document=data_bytes,
                    prompt=prompt,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    auto_size=auto_size,
                    mode=mode,
                    manage_engine=False,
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

    if manage_engine:
        _shutdown_llm()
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
            manage_engine=True,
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
            manage_engine=True,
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

        md = parse_document.remote(image, mode=mode, auto_size=auto_size, prompt=prompt, manage_engine=True, verbose=verbose)
        # Determine output destination
        fallback_stem = Path(document_filename).stem if document_filename else "output"
        out_path, dir_like = _resolve_single_output_path(output, fallback_stem)
        if out_path is not None:
            _write_text(str(md), out_path)
            print(f"Wrote {out_path}")
        else:
            print(md)