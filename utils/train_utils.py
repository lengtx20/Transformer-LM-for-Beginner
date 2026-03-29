"""Training loop helpers: LR, AdamW groups, AMP, validation, early-stop checkpointing."""

from __future__ import annotations

import math

import tiktoken
import torch
import torch.nn as nn

from config.full import Config
from model.transformer import Transformer
from utils.batches import get_batch


def adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_adamw(model: nn.Module, cfg: Config) -> torch.optim.AdamW:
    if cfg.adamw_decoupled_weight_decay:
        params = adamw_param_groups(model, cfg.weight_decay)
        return torch.optim.AdamW(params, lr=cfg.learning_rate)
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )


def lr_at_step(step: int, cfg: Config) -> float:
    if not cfg.use_lr_schedule:
        return cfg.learning_rate
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    t = step - cfg.warmup_steps
    T = max(1, cfg.max_iters - cfg.warmup_steps)
    return cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * 0.5 * (1.0 + math.cos(math.pi * t / T))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def amp_enabled(cfg: Config, device: torch.device) -> bool:
    return bool(cfg.use_amp and device.type == "cuda")


def grad_scaler(use_amp: bool) -> torch.amp.GradScaler | None:
    return torch.amp.GradScaler("cuda") if use_amp else None


@torch.no_grad()
def estimate_loss(
    model: Transformer,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: Config,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.batch_size, cfg.context_length)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def should_eval(step: int, cfg: Config) -> bool:
    return step % cfg.eval_interval == 0 or step == cfg.max_iters - 1


def training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> None:
    xb, yb = xb.to(device), yb.to(device)
    optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(xb, yb)
        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        _, loss = model(xb, yb)
        loss.backward()
        if grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()


class BestCheckpointTracker:
    """Tracks lowest val loss and a CPU copy of weights; signals when patience is exhausted."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_val = float("inf")
        self.best_state: dict[str, torch.Tensor] | None = None
        self._bad_evals = 0

    def update(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_val:
            self.best_val = val_loss
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self._bad_evals = 0
            return False
        self._bad_evals += 1
        return self._bad_evals >= self.patience


def load_best_state(model: nn.Module, tracker: BestCheckpointTracker) -> None:
    if tracker.best_state is not None:
        model.load_state_dict(tracker.best_state)


@torch.no_grad()
def print_generation_sample(
    model: Transformer,
    train_data: torch.Tensor,
    cfg: Config,
    device: torch.device,
    use_amp: bool,
    max_new_tokens: int = 500,
) -> None:
    model.eval()
    enc = tiktoken.get_encoding(cfg.tiktoken_encoding)
    seed = train_data[: cfg.context_length].unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        ids = model.generate(seed, max_new_tokens=max_new_tokens)
    print(enc.decode(ids[0].tolist()))
