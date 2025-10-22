# Self-hosted DeepSeek-OCR on Modal

Run high-quality document OCR using DeepSeek-OCR on Modal with GPU acceleration.

A [Modal account](https://modal.com) is required.

## Project layout

- `main.py`: Modal app containing the `parse_document` function and a local entrypoint.

## Quick start (local test via Modal)

```bash
uv run modal run main.py
```

This downloads a sample receipt image and prints the detected text:

![Sample receipt](https://modal-cdn.com/cdnbot/Brandys-walmart-receipt-8g68_a_hk_f9c25fce.webp)

```
Give us feedback @ survey.walmart.com  
Thank you! ID #: 70D2B31HZRS2  

Walmart  

702-639-1202 Mgr: SHI REEN  
5940 LOSEE RD  
NORTH LAS VEGAS NV 89081  

ST# 04339 OP# 009046 TE# 415 TR# 08545  
VINYL GLOVES 019339700848 11.72 X  
AJAX DISHLIM 003500049863 2.96 X  
ADVIL DUAL18 0305730147181 3.98 X  
MCC/SCH PARS 005210000738 F 2.44 0  
VINYL GLOVES 019339700845 11.72 X  
SUBTOY AL 32.82  
TAX 1 8.375 % 2.54  
VISA TH:ND 35.36  

US DEBIT 037175  
APPROVAL # 122400480186  
REF # 461224669734380  
TRANS ID - HHRT  
VALIDATION - HHRT  
PAYMENT SERVICE - E  
AID A0000000980840  
AAC A97E6F4D6D3076AE  
TERMINAL # SC012072  

08/12/21 11:36:18  
CHANGE DUE 0.00  
# ITEMS SOLD 5  
TC# 5312 0305 0836 2911 9351  

Low Prices You Can Trust. Every Day.  
08/12/21 11:36:18  
***CUSTOMER COPY***
```

## Process your own image

```bash
uv run modal run main.py --document-filename /path/to/image.png
# optional knobs
uv run modal run main.py --document-filename /path/to/image.png --mode gundam
uv run modal run main.py --document-filename /path/to/image.png --auto-size true
uv run modal run main.py --document-filename /path/to/image.png --prompt "<|grounding|>Convert the document to markdown."
```

## Modes and sizing

- Default: Native Base (1024/1024, no crop). Good general baseline.
- `--mode gundam`: 1024 (global) + 640 tiles.
- `--auto-size true`: Selects a native square size based on image dimensions (640, 1024, or 1280).

## Prompting

- This service automatically prepends the special tokens `<image>\n` if you omit them.
  - Thus, `--prompt "<|grounding|>Convert the document to markdown."` is equivalent to `--prompt "<image>\n<|grounding|>Convert the document to markdown."`
- Defaults here keep `<image>\nFree OCR.` for plain OCR. You can pass any prompt when calling `parse_document`.

## Advanced prompting

- Deep parsing (figure/image-in-document):
```text
Parse the figure.
```
Generates structured outputs for charts (tables), dense captions, chemistry (SMILES), or geometric figures.

- General vision tasks:
  - Description:
    ```text
    Describe this image in detail.
    ```
  - Object identification/bounding boxes:
    ```text
    Identify all objects in the image and output them in bounding boxes.
    ```
  - Layout-aware OCR with the special token `<|grounding|>` to tell the model to pay attention to the visual structure:
    ```text
    <|grounding|>Convert the document to markdown.
    ```
  - Referencing specific text with the `<|ref|>` token:
    ```text
    Locate <|ref|>apples and bananas<|/ref|> in the image and return the bounding box.
    ```

## Programmatic usage (Python)

```python
import modal
from pathlib import Path

app_fn = modal.Function.from_name("deepseek-ocr-jobs", "parse_document")
image_bytes = Path("./doc.png").read_bytes()
md = app_fn.call(image_bytes, mode="gundam")  # or mode="base"
print(md)
```

## Troubleshooting

- If outputs degrade, try switching `--mode gundam`.
