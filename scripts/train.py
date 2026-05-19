import argparse
from pathlib import Path

import yaml

from torch_transformer.config import DataConfig, ModelConfig, TrainConfig
from torch_transformer.data import load_tokens
from torch_transformer.model import DecoderLM
from torch_transformer.train import train


def load_config(path: str):
    with open(path) as f:
        d = yaml.safe_load(f)
    return ModelConfig(**d["model"]), TrainConfig(**d["train"]), DataConfig(**d["data"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/small.yaml"))
    args = parser.parse_args()

    mcfg, tcfg, dcfg = load_config(args.config)
    tokens, tokenizer = load_tokens(dcfg)
    mcfg.vocab_size = tokenizer.vocab_size
    model = DecoderLM(mcfg)
    train(model, tokens, mcfg, tcfg, dcfg)


if __name__ == "__main__":
    main()
