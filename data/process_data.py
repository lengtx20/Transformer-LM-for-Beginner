"""Load local corpus and tokenize (download logic lives in fetch_corpus)."""

from pathlib import Path
from typing import Optional

import tiktoken
import torch

from data.fetch_corpus import DEFAULT_TEXT_URL, ensure_raw_text


def load_tokenized_corpus(
    raw_rel_path: str = "data/sales_textbook.txt",
    url: Optional[str] = DEFAULT_TEXT_URL,
    train_ratio: float = 0.9,
    encoding_name: str = "cl100k_base",
) -> tuple[torch.Tensor, torch.Tensor, int]:
    root = Path(__file__).resolve().parent.parent
    raw_path = root / raw_rel_path
    if url is not None:
        ensure_raw_text(raw_path, url)

    text = raw_path.read_text(encoding="utf-8")
    enc = tiktoken.get_encoding(encoding_name)
    ids = enc.encode(text)
    max_id = max(ids)
    tokens = torch.tensor(ids, dtype=torch.long)

    split = int(len(tokens) * train_ratio)
    train_data, val_data = tokens[:split], tokens[split:]
    print(f"[INFO] Tokenized length: {len(ids)} | train {train_data.shape} | val {val_data.shape} | max_id {max_id}")
    return train_data, val_data, max_id
