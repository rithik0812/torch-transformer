from typing import Dict, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from .config import DataConfig


def load_tokens(cfg: DataConfig) -> Tuple[Dict[str, torch.Tensor], AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
    ds = load_dataset(cfg.dataset, cfg.subset)

    def encode(split: str) -> torch.Tensor:
        text = "\n\n".join(t for t in ds[split]["text"] if t.strip())
        ids = tokenizer.encode(text)
        return torch.tensor(ids, dtype=torch.long)

    tokens = {"train": encode("train"), "val": encode("validation")}
    return tokens, tokenizer


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = tokens.size(0) - seq_len - 1
    ix = torch.randint(0, n, (batch_size,))
    x = torch.stack([tokens[i : i + seq_len] for i in ix])
    y = torch.stack([tokens[i + 1 : i + 1 + seq_len] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
