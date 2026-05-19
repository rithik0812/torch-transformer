import torch

from torch_transformer.config import ModelConfig
from torch_transformer.model import DecoderLM


def _cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=100,
        n_layer=2,
        n_head=4,
        d_model=32,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_forward_shapes_no_targets():
    model = DecoderLM(_cfg())
    x = torch.randint(0, 100, (2, 8))
    logits, loss = model(x)
    assert logits.shape == (2, 8, 100)
    assert loss is None


def test_forward_with_targets_returns_scalar_loss():
    model = DecoderLM(_cfg())
    x = torch.randint(0, 100, (2, 8))
    y = torch.randint(0, 100, (2, 8))
    logits, loss = model(x, y)
    assert logits.shape == (2, 8, 100)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_attention_extraction():
    cfg = _cfg(n_layer=3)
    model = DecoderLM(cfg)
    x = torch.randint(0, 100, (1, 8))
    logits, loss, attns = model(x, return_attn=True)
    assert logits.shape == (1, 8, 100)
    assert loss is None
    assert len(attns) == 3
    assert attns[0].shape == (1, 4, 8, 8)


def test_weight_tying():
    model = DecoderLM(_cfg())
    assert model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_max_seq_len_enforced():
    cfg = _cfg(max_seq_len=8)
    model = DecoderLM(cfg)
    x = torch.randint(0, 100, (1, 9))
    try:
        model(x)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError for input longer than max_seq_len")
