import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len=100) -> None:
        super().__init__()
        pe: torch.Tensor = torch.zeros(max_len, d_model)
        position: torch.Tensor = torch.arange(0, max_len).unsqueeze(1)
        div_term: torch.Tensor = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return x


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k: int = d_model // num_heads
        self.num_heads = num_heads

        self.qkv: nn.Linear = nn.Linear(d_model, d_model * 3)
        self.out: nn.Linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv: torch.Tensor = self.qkv(x)  # [B, T, 3C]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        scores: torch.Tensor = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        attn: torch.Tensor = scores.softmax(dim=-1)
        context: torch.Tensor = attn @ v  # [B, num_heads, T, d_k]
        context = context.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(context)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dim_ff: int) -> None:
        super().__init__()
        self.net: nn.Sequential = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.ReLU(), nn.Linear(dim_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dim_ff: int) -> None:
        super().__init__()
        self.attn: MultiHeadSelfAttention = MultiHeadSelfAttention(d_model, num_heads)
        self.ff: FeedForward = FeedForward(d_model, dim_ff)
        self.norm1: nn.LayerNorm = nn.LayerNorm(d_model)
        self.norm2: nn.LayerNorm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model=32,
        num_heads=2,
        dim_ff=64,
        num_layers=1,
        max_len=100,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.dim_ff = dim_ff
        self.num_layers = num_layers
        self.max_len = max_len
        self.save_path: Optional[str] = None
        self.embed: nn.Embedding = nn.Embedding(vocab_size, d_model)
        self.pos: PositionalEncoding = PositionalEncoding(d_model, max_len)
        self.layers: nn.Sequential = nn.Sequential(
            *[TransformerBlock(d_model, num_heads, dim_ff) for _ in range(num_layers)]
        )
        self.output: nn.Linear = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        x = self.pos(x)
        x = self.layers(x)
        return self.output(x)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts the last token's embedding from the transformer model.
        The last token's embedding is used as a representation of the entire sequence
        because it encodes the context of the entire input sequence."""
        x = self.embed(x)
        x = self.pos(x)
        x = self.layers(x)
        last: torch.Tensor = x[:, -1, :].unsqueeze(1)  # [B, 1, d_model]
        return last

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": {
                "vocab_size": self.vocab_size,
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "dim_ff": self.dim_ff,
                "num_layers": self.num_layers,
                "max_len": self.max_len,
            },
            "state_dict": self.state_dict(),
            "save_path": self.save_path,
        }
