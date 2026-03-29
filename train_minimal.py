"""Minimal training: data, loop, checkpoint, small rollout (no val / AMP / early stop)."""

from pathlib import Path

import torch

from config import ConfigMinimal
from data.process_data import load_tokenized_corpus
from model.transformer import Transformer
from utils.batches import get_batch
from utils.generation import print_corpus_rollout


def main() -> None:
    cfg = ConfigMinimal()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data, _, max_id = load_tokenized_corpus(encoding_name=cfg.tiktoken_encoding)
    cfg.max_token_value = max_id

    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.0)

    ckpt = Path(__file__).resolve().parent / "output" / "model_minimal.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    log_every = max(1, cfg.max_iters // 25)

    model.train()
    for step in range(cfg.max_iters):
        xb, yb = get_batch(train_data, cfg.batch_size, cfg.context_length)
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        optimizer.step()

        if step % log_every == 0 or step == cfg.max_iters - 1:
            print(f"step {step:5d} | train {loss.item():.4f}", flush=True)

    torch.save(model.state_dict(), ckpt)
    print(f"saved: {ckpt}", flush=True)

    print_corpus_rollout(
        model,
        train_data,
        cfg.context_length,
        device,
        cfg.tiktoken_encoding,
        use_amp=False,
    )


if __name__ == "__main__":
    main()
