import argparse

import torch
from transformers import AutoTokenizer

from torch_transformer.model import DecoderLM
from torch_transformer.visualize import get_attention_maps, plot_attention


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--out", default="attention.png")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = DecoderLM(ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    model.to(args.device)

    tokenizer = AutoTokenizer.from_pretrained(ckpt["data_config"].tokenizer)
    ids = tokenizer.encode(args.text)[: model.cfg.max_seq_len]
    input_ids = torch.tensor(ids, dtype=torch.long, device=args.device).unsqueeze(0)

    attns = get_attention_maps(model, input_ids)
    tokens = [tokenizer.decode([i]) for i in ids]
    plot_attention(attns, tokens, args.layer, args.head, save_path=args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
