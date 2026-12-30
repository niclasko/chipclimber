"""A small causal transformer: RoPE, RMSNorm, SwiGLU, tied embeddings, KV cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import tokenizer as tk
from .plan import NO_CUE, cues


@dataclass
class ModelConfig:
    vocab: int
    context: int = 1536
    dim: int = 320
    layers: int = 6
    heads: int = 5
    hidden: int = 864
    dropout: float = 0.1
    ternary: bool = False
    extras: tuple[str, ...] = ()  # see tokenizer.EXTRAS


def rope(context: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    frequencies = 10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(context).float(), frequencies)
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).type_as(x)


class Cache:
    """Past keys and values of one layer, in memory reserved once instead of regrown every step."""

    def __init__(self, capacity: int):
        self.capacity, self.length, self.memory = capacity, 0, None
        self.reminder = None

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memory is None:
            batch, heads, _, dim = k.shape
            self.memory = k.new_empty(2, batch, heads, self.capacity, dim)
        end = self.length + k.shape[2]
        self.memory[0, :, :, self.length : end] = k
        self.memory[1, :, :, self.length : end] = v
        self.length = end
        return self.memory[0, :, :, :end], self.memory[1, :, :, :end]


def ternarize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every weight as -1, 0 or +1, and one scale per row."""
    scale = weight.abs().mean(1, keepdim=True).clamp(min=1e-9)
    return (weight / scale).round().clamp(-1, 1), scale


class TernaryLinear(nn.Linear):
    """Computes with ternary weights, while training nudges the precise ones behind them."""

    def forward(self, x):
        signs, scale = ternarize(self.weight)
        return F.linear(x, self.weight + (signs * scale - self.weight).detach())


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.norm1, self.norm2 = nn.RMSNorm(c.dim, eps=1e-6), nn.RMSNorm(c.dim, eps=1e-6)
        linear = TernaryLinear if c.ternary else nn.Linear
        self.qkv = linear(c.dim, 3 * c.dim, bias=False)
        self.out = linear(c.dim, c.dim, bias=False)
        self.up = linear(c.dim, 2 * c.hidden, bias=False)
        self.down = linear(c.hidden, c.dim, bias=False)

    def forward(self, x, cos, sin, cache=None):
        batch, time, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch, time, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = rotate(qkv[0], cos, sin), rotate(qkv[1], cos, sin), qkv[2]
        if cache is not None:
            k, v = cache.append(k, v)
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
        self.cue = None
        if "recall" in config.extras:
            self.cue = nn.Linear(config.dim, config.dim, bias=False)
        self.reminder = None
        if "reminder" in config.extras:
            self.reminder = nn.Linear(config.dim, config.dim, bias=False)
        cos, sin = rope(config.context, config.dim // config.heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, parameter in self.named_parameters():
            if parameter.dim() == 2:
                residual = name.endswith(("out.weight", "down.weight"))
                std = 0.02 / (2 * config.layers) ** 0.5 if residual else 0.02
                nn.init.normal_(parameter, std=std)

    def new_cache(self) -> list[Cache]:
        return [Cache(self.config.context) for _ in self.blocks]

    def remind(self, tokens: torch.Tensor) -> torch.Tensor:
        """The story labels of the song each token belongs to, so they stay in view all along."""
        controls = tk.controls_for(self.config.extras)
        places = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
        begins = (tokens == tk.ID["BOS"]) | (tokens == tk.ID["CONT"])
        start = torch.where(begins, places, 0).cummax(1).values
        total = 0
        for name in tk.STORY:
            where = (start + 1 + controls.index(name)).clamp(max=tokens.shape[1] - 1)
            total = total + self.embed(tokens.gather(1, where))
        inside = places >= start + len(controls)
        return self.reminder(total) * inside.unsqueeze(-1)

    def forward(
        self,
        tokens: torch.Tensor,
        cache: list[Cache] | None = None,
        cue: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits for every position. Pass `new_cache()` as `cache` to decode stepwise.

        `cue` comes from plan.Recall. Whole songs can leave it out, single steps cannot.
        """
        start = cache[0].length if cache else 0
        assert start == 0 or tokens.shape[1] == 1, "feed one token at a time once the cache is warm"
        window = slice(start, start + tokens.shape[1])
        x = self.embed(tokens)
        if self.cue is not None:
            if cue is None:
                assert start == 0, "single steps need their cue"
                cue = torch.tensor(cues(tokens.tolist()), device=tokens.device)
            x = x + self.cue(self.embed(cue)) * (cue != NO_CUE).unsqueeze(-1)
        if self.reminder is not None:
            if start == 0:
                reminder = self.remind(tokens)
                if cache is not None:
                    cache[0].reminder = reminder[:, -1:]
            else:
                reminder = cache[0].reminder
            x = x + reminder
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


def start_weights(model: ChipClimber, path: str | Path) -> None:
    """Begin with another model's weights. Tokens it did not know keep their random start."""
    weights = torch.load(path, map_location="cpu", weights_only=True)["weights"]
    known = weights["embed.weight"]
    if len(known) < model.config.vocab:
        rows = model.embed.weight.detach().cpu().clone()
        rows[: len(known)] = known
        rows[len(known) :] *= known.std() / rows[len(known) :].std()
        weights["embed.weight"] = rows
    if model.cue is not None:
        weights.setdefault("cue.weight", model.cue.weight.detach().cpu())
    if model.reminder is not None:
        weights.setdefault("reminder.weight", model.reminder.weight.detach().cpu())
    model.load_state_dict(weights)


def load(path: str | Path, device: torch.device | str = "cpu") -> ChipClimber:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ChipClimber(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()
