"""Load a saved LM checkpoint and run autoregressive generation."""

import argparse
import sys
from pathlib import Path

import tiktoken
import torch

from config import Config, ConfigMinimal
from model.transformer import Transformer


def main() -> None:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Generate text from a saved Transformer LM.")
    p.add_argument("--ckpt", type=Path, default=None, help="Default: output/model.pt or model_minimal.pt with --minimal")
    p.add_argument("--prompt", default="The salesperson")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--encoding", default=None, help="tiktoken encoding; default from Config / ConfigMinimal")
    p.add_argument("--minimal", action="store_true", help="Use ConfigMinimal (same as train_minimal.py)")
    args = p.parse_args()

    ckpt = args.ckpt or (root / "output" / ("model_minimal.pt" if args.minimal else "model.pt"))
    if not ckpt.is_file():
        sys.exit(f"Checkpoint not found: {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt, map_location=device)

    cfg = ConfigMinimal() if args.minimal else Config()
    w = state["token_embedding.weight"]
    cfg.max_token_value = w.shape[0] - 1
    if w.shape[1] != cfg.d_model:
        sys.exit(
            f"d_model mismatch: ckpt has {w.shape[1]}, config has {cfg.d_model}. "
            f"Try {'omitting' if args.minimal else 'adding'} --minimal."
        )

    model = Transformer(cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    enc_name = args.encoding or cfg.tiktoken_encoding
    enc = tiktoken.get_encoding(enc_name)
    idx = torch.tensor(enc.encode(args.prompt), dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=args.max_new_tokens)

    print(enc.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
