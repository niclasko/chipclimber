"""Rehearse: reinforcement learning that rewards songs for bringing their melodies back.

The model writes songs, every bar gets points, and choices that led to more points than usual become
more likely. A leash (KL divergence) keeps it close to the model it started from.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import plan
from . import tokenizer as tk
from .generate import RETURNS, STEADY, Grammar, generate
from .hits import requests
from .model import load, pick_device, save

BARS = 16
TARGETS = {"any": 0.43, "rare": 0.12, "some": 0.27, "often": 0.5}  # 0.43 is what real songs do
PLAN, CHORD, STILL, LOOP = 0.3, 0.4, 1.5, 0.5  # weights, next to 1 for a returning melody
TEMPERATURE = 1.1
_LIKE = torch.tensor([t.startswith("like_") and t != "like_new" for t in tk.VOCAB])


def _looped(notes: list[tk.Note]) -> set[int]:
    """Which notes repeat a loop of 1 to 3 notes four times in a row."""
    pitches, found = [n.pitch for n in notes], set()
    for period in (1, 2, 3):
        span = 4 * period
        for i in range(len(pitches) - span + 1):
            if pitches[i : i + span] == pitches[i : i + period] * 4:
                found.update(range(i, i + span))
    return found


def rewards(song: list[int], wish: str = "any") -> np.ndarray:
    """Points per bar. Returning melodies earn points until the song has as many as asked for."""
    count = song.count(tk.ID["BAR"])
    notes = [n for n in tk.decode(song).notes if n.start < count * tk.UNITS_PER_BAR]
    tunes = plan.melody_bars(notes, count)
    _, degree = plan.sources(tunes)  # bars without a melody never count as a return
    names = plan.chords(notes, count)

    def alike(a: int, b: int) -> float:
        either = tunes[a] | tunes[b]
        return len(tunes[a] & tunes[b]) / len(either) if either else 1.0

    points, target, so_far = np.zeros(count), TARGETS[wish] * (BARS - 1), 0.0
    for i in range(1, count):
        before, so_far = so_far, so_far + degree[i]
        points[i] += min(so_far, target) - min(before, target)
        points[i] -= max(so_far - target, 0) - max(before - target, 0)
        points[i] -= STILL * (alike(i, i - 1) > 0.8)
    for voice in ("p1", "p2"):
        own = [n for n in notes if n.voice == voice]
        looped = _looped(own)
        for i, n in enumerate(own):
            size = sum(v == voice for v, _, _ in tunes[n.start // tk.UNITS_PER_BAR])
            points[n.start // tk.UNITS_PER_BAR] -= LOOP / 2 * (i in looped) / size
    bar = -1
    for token in song:
        kind, _, value = tk.VOCAB[token].partition("_")
        if kind == "BAR":
            bar += 1
        elif kind == "like" and value != "new":
            source = bar - (bar - int(value)) % tk.PLAN_BARS
            points[bar] += PLAN * (alike(bar, source) - plan.ALIKE)
        elif kind == "chord" and value != "none":
            points[bar] += CHORD * ((names[bar] == value) - 0.4)
    return points


def advantages(points: list[np.ndarray], wishes: list[str], fade: float = 0.9) -> np.ndarray:
    """How much better each bar and what followed went than usual for that bar and wish."""
    table = np.full((len(points), BARS), np.nan)
    for row, own in zip(table, points):
        total = 0.0
        for i in reversed(range(len(own))):
            total = own[i] + fade * total
            row[i] = total
    for wish in set(wishes):
        same = np.array([w == wish for w in wishes])
        table[same] -= np.nanmean(table[same], axis=0)
    return np.nan_to_num(table / max(np.nanstd(table), 1e-6))


def lay_out(songs: list[list[int]], gains: np.ndarray, extras: tuple[str, ...]):
    """Arrays for training: tokens, which choices were open, how calmly they were made, and gains."""
    prefix, length = 1 + len(tk.controls_for(extras)), max(map(len, songs))
    tokens = np.zeros((len(songs), length), dtype=np.int64)
    open_ = np.zeros((len(songs), length - 1, len(tk.VOCAB)), dtype=bool)
    calm = np.ones((len(songs), length - 1), dtype=np.float32)
    gain = np.zeros((len(songs), length - 1), dtype=np.float32)
    counts = np.zeros((len(songs), length - 1), dtype=bool)
    for row, song in enumerate(songs):
        tokens[row, : len(song)] = song
        grammar, recall = Grammar(BARS, extras=extras), plan.Recall()
        for i in range(prefix, len(song)):
            open_[row, i - 1] = grammar.allowed()
            planning = grammar.kind == "at"
            calm[row, i - 1] = 1 if planning else STEADY if recall.source else TEMPERATURE
            counts[row, i - 1] = open_[row, i - 1].sum() > 1
            grammar.push(song[i])
            recall.push(song[i])
            gain[row, i - 1] = gains[row, min(grammar.bar, BARS) - 1]
    return tokens, open_, calm, gain, counts


def chances(model, tokens, open_, calm) -> torch.Tensor:
    """Log probabilities as generate() draws them, so what is learned is what will be played."""
    with torch.autocast(tokens.device.type, torch.bfloat16, enabled=tokens.device.type == "cuda"):
        logits = model(tokens[:, :-1])
    planning = open_[..., _LIKE.to(tokens.device)].any(-1, keepdim=True)
    favour = np.log(RETURNS) * (planning & _LIKE.to(tokens.device))
    logits = (logits.float() + favour) / calm.unsqueeze(-1)
    closed = ~open_ & open_.any(-1, keepdim=True)
    return logits.masked_fill(closed, -1e9).log_softmax(-1)


def rehearse(
    root: Path,
    start: Path,
    out: Path,
    minutes: float = 60,
    songs: int = 80,
    lr: float = 1e-4,
    leash: float = 0.3,
    seed: int = 0,
) -> Path:
    device = pick_device()
    model, teacher = load(start, device), load(start, device)
    extras = tuple(model.config.extras)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0)
    rng, began, log, step = np.random.default_rng(seed), time.time(), [], 0
    out.mkdir(parents=True, exist_ok=True)
    while time.time() - began < minutes * 60:
        asked = requests(root, songs, 10_000_000 + 1000 * seed + step)
        wishes = [str(rng.choice(["any"] * 3 + ["rare", "some", "often"])) for _ in asked]
        asked = [c | ({"theme": w} if w != "any" else {}) for c, w in zip(asked, wishes)]
        if "labels" not in extras:
            wishes = ["any"] * songs
        made = generate(model, asked, BARS, TEMPERATURE, guidance=1, batch=songs)
        points = [rewards(song, wish) for song, wish in zip(made, wishes)]
        arrays = lay_out(made, advantages(points, wishes), extras)
        tokens, open_, calm, gain, counts = (torch.from_numpy(a).to(device) for a in arrays)
        parts, drift = torch.arange(songs, device=device).split(8), []
        with torch.no_grad():
            chosen = tokens[:, 1:].unsqueeze(-1)
            before = [
                chances(model, tokens[p], open_[p], calm[p]).gather(-1, chosen[p]) for p in parts
            ]
        order = rng.permutation(len(parts))
        for chunk in np.array_split(order, 5):
            total = sum(counts[parts[k]].sum() for k in chunk)
            for k in chunk:
                p = parts[k]
                now = chances(model, tokens[p], open_[p], calm[p])
                with torch.no_grad():
                    was = chances(teacher, tokens[p], open_[p], calm[p])
                ratio = (now.gather(-1, chosen[p]) - before[k]).squeeze(-1).exp()
                g = gain[p]
                value = torch.minimum(ratio * g, ratio.clamp(0.8, 1.2) * g)
                away = (now.exp() * (now - was)).sum(-1)
                ((leash * away - value) * counts[p]).sum().div(total).backward()
                drift.append((away * counts[p]).sum().item() / counts[p].sum().item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        plain = [s for s, w in zip(made, wishes) if w == "any"]
        entry = {
            "step": step,
            "minutes": round((time.time() - began) / 60, 1),
            "points": round(float(np.mean([p.sum() for p in points])), 3),
            "drift": round(float(np.mean(drift)), 4),
            **{k: round(v, 3) for k, v in health(plain).items()},
        }
        log.append(entry)
        print(json.dumps(entry), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        if step % 10 == 0:
            save(model, out / "best.pt", step=step)
            save(model, out / f"step{step}.pt", step=step)
    save(model, out / "best.pt", step=step)
    return out / "best.pt"


def health(songs: list[list[int]]) -> dict[str, float]:
    """What to watch besides the points, including ways to cheat such as silent bars."""
    returning, still, silent, notes_per_bar = [], [], [], []
    for song in songs:
        count = song.count(tk.ID["BAR"])
        notes = [n for n in tk.decode(song).notes if n.start < count * tk.UNITS_PER_BAR]
        tunes = plan.melody_bars(notes, count)
        returning.append(np.mean(plan.sources(tunes)[1][1:]) if count > 1 else 0)
        pairs = list(zip(tunes, tunes[1:]))
        still.append(np.mean([a == b or len(a & b) > 0.8 * len(a | b) for a, b in pairs] or [0]))
        silent.append(np.mean([not t for t in tunes]))
        notes_per_bar.append(len(notes) / max(1, count))
    return {
        "returning": float(np.mean(returning)),
        "still": float(np.mean(still)),
        "silent": float(np.mean(silent)),
        "notes": float(np.mean(notes_per_bar)),
    }
