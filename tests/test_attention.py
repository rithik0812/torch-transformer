import torch

from torch_transformer.attention import CausalSelfAttention


def test_output_shape():
    attn = CausalSelfAttention(d_model=32, n_head=4, dropout=0.0)
    x = torch.randn(2, 8, 32)
    out = attn(x)
    assert out.shape == (2, 8, 32)


def test_weights_shape():
    attn = CausalSelfAttention(d_model=32, n_head=4, dropout=0.0)
    x = torch.randn(2, 8, 32)
    out, weights = attn(x, return_attn=True)
    assert out.shape == (2, 8, 32)
    assert weights.shape == (2, 4, 8, 8)


def test_causal_mask_zero_upper_triangle():
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=32, n_head=4, dropout=0.0)
    x = torch.randn(2, 8, 32)
    _, weights = attn(x, return_attn=True)
    T = weights.size(-1)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    masked = weights.masked_select(upper)
    assert torch.all(masked == 0)


def test_attention_rows_sum_to_one():
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=32, n_head=4, dropout=0.0)
    x = torch.randn(2, 8, 32)
    _, weights = attn(x, return_attn=True)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
