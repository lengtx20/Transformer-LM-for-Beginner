"""Lightweight decoding / rollout (no dependency on full training Config)."""

import tiktoken
import torch
import torch.nn as nn


@torch.no_grad()
def print_corpus_rollout(
    model: nn.Module,
    train_data: torch.Tensor,
    context_length: int,
    device: torch.device,
    tiktoken_encoding: str,
    *,
    use_amp: bool = False,
    max_new_tokens: int = 500,
) -> None:
    model.eval()
    enc = tiktoken.get_encoding(tiktoken_encoding)
    seed = train_data[:context_length].unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        ids = model.generate(seed, max_new_tokens=max_new_tokens)
    print(enc.decode(ids[0].tolist()))
