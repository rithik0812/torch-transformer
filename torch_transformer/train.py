import math
import os
import time
from typing import Dict

import torch

from .checkpoint import save_checkpoint
from .config import DataConfig, ModelConfig, TrainConfig
from .data import get_batch


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    iters: int,
    device: str,
):
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(tokens, batch_size, seq_len, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    if was_training:
        model.train()
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def lr_schedule(step: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * step / warmup_steps
    return base_lr


def train(
    model: torch.nn.Module,
    tokens: Dict[str, torch.Tensor],
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    dcfg: DataConfig,
) -> None:
    torch.manual_seed(tcfg.seed)
    device = tcfg.device
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
    )

    os.makedirs(tcfg.ckpt_dir, exist_ok=True)
    t0 = time.time()

    for step in range(1, tcfg.max_steps + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_schedule(step, tcfg.lr, tcfg.warmup_steps)

        x, y = get_batch(tokens["train"], tcfg.batch_size, dcfg.seq_len, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if step % tcfg.eval_interval == 0 or step == tcfg.max_steps:
            val_loss, val_ppl = evaluate(
                model, tokens["val"], tcfg.batch_size, dcfg.seq_len, tcfg.eval_iters, device
            )
            elapsed = time.time() - t0
            print(
                f"step {step:5d} | train_loss {loss.item():.4f} | "
                f"val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f} | {elapsed:.1f}s"
            )
            path = os.path.join(tcfg.ckpt_dir, f"step_{step}.pt")
            save_checkpoint(path, model, optimizer, step, mcfg, tcfg, dcfg)
