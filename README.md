# torch-transformer

A compact decoder-only Transformer language model in PyTorch. The codebase is
written to expose the internals: causal multi-head attention, learned token and
position embeddings, pre-LayerNorm residual blocks, weight-tied output head,
and an attention-extraction path for inspection.

The default configuration is sized to run a smoke test on CPU against
WikiText-2.

## Layout

```
torch_transformer/   core library (model, training, sampling, viz)
scripts/             thin CLI entrypoints
configs/             YAML configurations
tests/               shape and causal-mask tests
```

## Install

```
pip install -e ".[dev]"
```

## Train

```
python scripts/train.py --config configs/small.yaml
```

Validation loss and perplexity are reported at every `eval_interval`.
Checkpoints are written to `train.ckpt_dir`.

## Generate

```
python scripts/generate.py --ckpt checkpoints/step_200.pt --prompt "The history of"
```

## Inspect attention

```
python scripts/visualize.py \
    --ckpt checkpoints/step_200.pt \
    --text "The quick brown fox" \
    --layer 0 --head 0 \
    --out attn.png
```

## Tests

```
pytest tests/
```

## Dataset

WikiText-2 (raw) loaded via `datasets.load_dataset`:
<https://huggingface.co/datasets/Salesforce/wikitext> (config
`wikitext-2-raw-v1`). Tokenization uses the GPT-2 BPE tokenizer from
`transformers`.

## Components

| File                              | Role                                              |
|-----------------------------------|---------------------------------------------------|
| `torch_transformer/config.py`     | Model, training, and data dataclasses             |
| `torch_transformer/attention.py`  | Causal multi-head self-attention                  |
| `torch_transformer/block.py`      | Pre-LN block: attention + MLP with residuals      |
| `torch_transformer/model.py`      | `DecoderLM` with tied token/position embeddings   |
| `torch_transformer/data.py`       | HF dataset loading and random chunk sampling      |
| `torch_transformer/train.py`      | Training loop, validation, loss + perplexity      |
| `torch_transformer/generate.py`   | Temperature and top-k sampling                    |
| `torch_transformer/checkpoint.py` | Save / load                                       |
| `torch_transformer/visualize.py`  | Attention heatmaps                                |
