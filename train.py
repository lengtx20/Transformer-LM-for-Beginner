"""Train the Transformer LM with validation, early stop, AMP, decoupled AdamW."""

from pathlib import Path

import torch

from config import Config
from data.process_data import load_tokenized_corpus
from model.transformer import Transformer
from utils import train_utils as tu


def main() -> None:
    cfg = Config()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data, val_data, max_id = load_tokenized_corpus(encoding_name=cfg.tiktoken_encoding)
    cfg.max_token_value = max_id

    use_amp = tu.amp_enabled(cfg, device)
    scaler = tu.grad_scaler(use_amp)

    model = Transformer(cfg).to(device)
    optimizer = tu.build_adamw(model, cfg)

    ckpt = Path(__file__).resolve().parent / "output" / "model.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    tracker = tu.BestCheckpointTracker(cfg.early_stop_patience)

    for step in range(cfg.max_iters):
        tu.set_optimizer_lr(optimizer, tu.lr_at_step(step, cfg))

        if tu.should_eval(step, cfg):
            losses = tu.estimate_loss(model, train_data, val_data, cfg, device, use_amp)
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"step {step:5d} | lr {lr:.2e} | train {losses['train']:.4f} | val {losses['val']:.4f}",
                flush=True,
            )
            if tracker.update(losses["val"], model):
                print(f"early stop at step {step} (best val {tracker.best_val:.4f})", flush=True)
                break

        xb, yb = tu.get_batch(train_data, cfg.batch_size, cfg.context_length)
        tu.training_step(model, optimizer, scaler, xb, yb, device, use_amp, cfg.grad_clip_norm)

    tu.load_best_state(model, tracker)
    torch.save(model.state_dict(), ckpt)
    print(f"saved (best val ~{tracker.best_val:.4f}): {ckpt}", flush=True)

    tu.print_generation_sample(model, train_data, cfg, device, use_amp)


if __name__ == "__main__":
    main()
