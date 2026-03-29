"""Optional download of raw text corpus (kept separate from tokenization)."""

from pathlib import Path

import requests

DEFAULT_TEXT_URL = (
    "https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/"
    "raw/main/sales_textbook.txt"
)


def ensure_raw_text(path: Path, url: str) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(requests.get(url, timeout=120).text, encoding="utf-8")
