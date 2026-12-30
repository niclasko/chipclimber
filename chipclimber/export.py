"""Write the model as one small int8 file that docs/engine.js can run without any libraries.

Layout: uint32 header size, JSON header (padded to 4 bytes), then every tensor in header order as
float32 row scales followed by int8 rows (padded to 4 bytes). Vectors are stored as plain float32.
Ternary matrices pack five weights into each byte, as the digits of a base-3 number.
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import tokenizer as tk
from .generate import RETURNS, STEADY
from .model import load, ternarize


def pack(signs: np.ndarray) -> bytes:
    digits = signs.astype(np.int64).ravel() + 1
    digits = np.pad(digits, (0, -len(digits) % 5)).reshape(-1, 5)
    return (digits @ 3 ** np.arange(5)).astype(np.uint8).tobytes()


def export(checkpoint: Path, target: Path, games: Path | None = None) -> int:
    model = load(checkpoint)
    tensors, blobs = [], []
    for name, tensor in model.state_dict().items():
        array = tensor.float().numpy()
        tensors.append({"name": name, "shape": list(array.shape)})
        if array.ndim == 1:
            blobs.append(array.astype("<f4").tobytes())
            continue
        if model.config.ternary and name.startswith("blocks."):
            tensors[-1]["ternary"] = True
            signs, scale = (part.numpy() for part in ternarize(tensor.float()))
            rows = pack(signs)
            blobs += [scale.astype("<f4").tobytes(), rows + b"\0" * (-len(rows) % 4)]
            continue
        scale = np.abs(array).max(1, keepdims=True).clip(1e-9) / 127
        rows = np.round(array / scale).astype(np.int8).tobytes()
        blobs += [scale.astype("<f4").tobytes(), rows + b"\0" * (-len(rows) % 4)]
    header = {
        "config": asdict(model.config),
        "vocab": tk.VOCAB[: model.config.vocab],
        "controls": tk.controls_for(model.config.extras),
        "steps": [tk.tempo_step(i) for i in range(tk.TEMPOS)],
        "games": json.loads(games.read_text(encoding="utf-8")) if games and games.exists() else {},
        "tensors": tensors,
        "recall": {"steady": STEADY, "returns": RETURNS} if model.cue is not None else None,
    }
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(struct.pack("<I", len(text)) + text + b"".join(blobs))
    return target.stat().st_size
