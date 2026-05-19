from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import torch


@torch.no_grad()
def get_attention_maps(model: torch.nn.Module, input_ids: torch.Tensor) -> List[torch.Tensor]:
    model.eval()
    _, _, attns = model(input_ids, return_attn=True)
    return attns


def plot_attention(
    attns: Sequence[torch.Tensor],
    tokens: Sequence[str],
    layer: int,
    head: int,
    save_path: Optional[str] = None,
):
    weights = attns[layer][0, head].cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(weights, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=6)
    ax.set_yticklabels(tokens, fontsize=6)
    ax.set_xlabel("key")
    ax.set_ylabel("query")
    ax.set_title(f"layer {layer} head {head}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
