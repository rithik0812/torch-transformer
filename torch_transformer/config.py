from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    d_ff: int = 512
    max_seq_len: int = 128
    dropout: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 200
    eval_interval: int = 50
    eval_iters: int = 10
    grad_clip: float = 1.0
    warmup_steps: int = 20
    seed: int = 42
    device: str = "cpu"
    ckpt_dir: str = "checkpoints"


@dataclass
class DataConfig:
    dataset: str = "Salesforce/wikitext"
    subset: str = "wikitext-2-raw-v1"
    tokenizer: str = "gpt2"
    seq_len: int = 128
