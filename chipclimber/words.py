"""Learn how everyday words relate to the music, using track titles and frozen word vectors.

Writes docs/words.json: {word: [scene index or -1, mood, energy]} for prompt.js to look up.
Needs `pip install model2vec`.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import tokenizer as tk
from .data import _tokenize

ENCODER = "minishlab/potion-base-8M"
SCENES = tk.SCENES[1:]
COMMON = 400  # the most frequent words ("because", "after") say nothing about music
MIN_SCENE_PROBABILITY = 0.17


def fit(x: torch.Tensor, y: list[int], classes: int, balance: bool = False) -> torch.nn.Linear:
    """Logistic regression. `balance` stops large classes from swallowing everything."""
    target = torch.tensor(y)
    weight = target.bincount(minlength=classes).clamp(min=1).float() ** -0.5 if balance else None
    layer = torch.nn.Linear(x.shape[1], classes)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(layer(x), target, weight=weight)
        loss = loss + 1e-3 * layer.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return layer.requires_grad_(False)


def learn_words(root: Path, target: Path) -> int:
    from model2vec import StaticModel

    encoder = StaticModel.from_pretrained(ENCODER)

    def encode(texts: list[str]) -> torch.Tensor:
        return torch.tensor(np.asarray(encoder.encode(texts, normalize=True))).float()

    files = sorted((root / "nesmdb_midi" / "train").glob("*.mid"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        songs = [
            (n, tk.decode(t).controls) for n, t in pool.map(_tokenize, files, chunksize=16) if t
        ]
    x = encode([tk.split_title(name)[1] or "music" for name, _ in songs])
    controls = [c for _, c in songs]
    named = [i for i, c in enumerate(controls) if c["scene"] != "any"]
    scene = fit(x[named], [SCENES.index(controls[i]["scene"]) for i in named], len(SCENES), True)
    mode = fit(x, [int(c["key"].endswith("major")) for c in controls], 2)
    energy = fit(x, [tk.ENERGIES.index(c["energy"]) for c in controls], len(tk.ENERGIES))

    words = [
        w for w in encoder.tokens if w.isascii() and w.isalpha() and w.islower() and len(w) > 2
    ]
    words = words[COMMON:]
    vectors = encode(words)
    chance, best = scene(vectors).softmax(1).max(1)
    major = mode(vectors)[:, 1] - mode(vectors)[:, 0]
    level = energy(vectors).softmax(1) @ torch.arange(len(tk.ENERGIES)).float()
    table = {}
    for word, p, s, m, e in zip(words, chance, best, major - major.mean(), level - level.mean()):
        table[word] = [
            int(s) if p >= MIN_SCENE_PROBABILITY else -1,
            round(m.item(), 1),
            round(e.item(), 1),
        ]
    target.write_text(json.dumps(table, separators=(",", ":")), encoding="utf-8")
    return len(table)
