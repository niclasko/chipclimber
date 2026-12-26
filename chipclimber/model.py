"""A small causal transformer: RoPE, RMSNorm, SwiGLU, tied embeddings, KV cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    vocab: int
    context: int = 1536
    dim: int = 320
    layers: int = 6
    heads: int = 5
    hidden: int = 864
    dropout: float = 0.1


def rope(context: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    frequencies = 10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(context).float(), frequencies)
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).type_as(x)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.norm1, self.norm2 = nn.RMSNorm(c.dim, eps=1e-6), nn.RMSNorm(c.dim, eps=1e-6)
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)
        self.up = nn.Linear(c.dim, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x, cos, sin, cache=None):
        batch, time, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch, time, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = rotate(qkv[0], cos, sin), rotate(qkv[1], cos, sin), qkv[2]
        if cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
            cache[:] = [k, v]
        # A single cached step may look at everything before it, so it needs no mask.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=time > 1)
        y = self.out(y.transpose(1, 2).reshape(batch, time, dim))
        x = x + F.dropout(y, self.dropout, self.training)
        gate, value = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + F.dropout(self.down(F.silu(gate) * value), self.dropout, self.training)


class ChipClimber(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.dim)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.dim, eps=1e-6)
        cos, sin = rope(config.context, config.dim // config.heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, parameter in self.named_parameters():
            if parameter.dim() == 2:
                residual = name.endswith(("out.weight", "down.weight"))
                std = 0.02 / (2 * config.layers) ** 0.5 if residual else 0.02
                nn.init.normal_(parameter, std=std)

    def forward(self, tokens: torch.Tensor, cache: list[list] | None = None) -> torch.Tensor:
        """Logits for every position. Pass one empty list per layer as `cache` to decode stepwise."""
        start = cache[0][0].shape[2] if cache and cache[0] else 0
        assert start == 0 or tokens.shape[1] == 1, "feed one token at a time once the cache is warm"
        window = slice(start, start + tokens.shape[1])
        x = self.embed(tokens)
        for i, block in enumerate(self.blocks):
            x = block(
                x, self.cos[window], self.sin[window], cache[i] if cache is not None else None
            )
        return F.linear(self.norm(x), self.embed.weight)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():  # NVIDIA CUDA and AMD ROCm both report as cuda
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def save(model: ChipClimber, path: Path, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"config": asdict(model.config), "weights": weights, **extra}, path)


def load(path: str | Path, device: torch.device | str = "cpu") -> ChipClimber:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ChipClimber(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()
