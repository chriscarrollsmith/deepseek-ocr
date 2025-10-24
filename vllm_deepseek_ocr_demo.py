from __future__ import annotations

from typing import List

from PIL import Image
from vllm import LLM, SamplingParams
from vllm.model_executor.models.deepseek_ocr import (
    NGramPerReqLogitsProcessor,
)


def run_batch_ocr(image_paths: List[str]) -> List[str]:
    """Run DeepSeek-OCR via vLLM on a batch of image files.

    Args:
        image_paths: List of paths to image files to OCR.

    Returns:
        A list of markdown strings, one per image in the same order.
    """

    # Create model instance following the vLLM guide
    llm = LLM(
        model="deepseek-ai/DeepSeek-OCR",
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        logits_processors=[NGramPerReqLogitsProcessor],
    )

    # Prepare batched inputs
    prompt = "<image>\nFree OCR."
    images = [Image.open(p).convert("RGB") for p in image_paths]
    model_input = [
        {"prompt": prompt, "multi_modal_data": {"image": img}}
        for img in images
    ]

    sampling_params = SamplingParams(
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

    outputs = llm.generate(model_input, sampling_params)
    return [o.outputs[0].text for o in outputs]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch OCR with DeepSeek-OCR via vLLM")
    parser.add_argument(
        "images",
        metavar="IMAGE",
        nargs="+",
        help="Path(s) to image files",
    )
    args = parser.parse_args()

    results = run_batch_ocr(args.images)
    for path, text in zip(args.images, results):
        print("=" * 60)
        print(f"File: {path}")
        print("-" * 60)
        print(text)
        print()


