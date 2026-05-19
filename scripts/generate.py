import argparse

import torch
from transformers import AutoTokenizer

from torch_transformer.generate import generate
from torch_transformer.model import DecoderLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = DecoderLM(ckpt["model_config"])
    model.load_state_dict(ckpt["model"])

    tokenizer_name = ckpt["data_config"].tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    text = generate(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
    )
    print(text)


if __name__ == "__main__":
    main()
