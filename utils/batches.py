"""Random LM batches (shared by minimal and full training entrypoints)."""

import torch


def get_batch(
    data: torch.Tensor, batch_size: int, context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    high = len(data) - context_length - 1
    idx = torch.randint(0, high, (batch_size,))
    x = torch.stack([data[i : i + context_length] for i in idx])
    y = torch.stack([data[i + 1 : i + context_length + 1] for i in idx])
    return x, y
