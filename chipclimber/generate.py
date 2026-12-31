"""Sample songs with a grammar mask, and measure how original they are."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import torch

from . import data
from . import tokenizer as tk
from .model import ChipClimber
from .plan import Recall

_KIND = [t.partition("_")[0] for t in tk.VOCAB]
_VALUE = [t.partition("_")[2] for t in tk.VOCAB]
_IS = {k: np.array([x == k for x in _KIND]) for k in set(_KIND)}
_POSITION = np.array([int(v) if k == "pos" else -1 for k, v in zip(_KIND, _VALUE)])
_AT = {k: np.array([t == f"at_{k}" for t in tk.VOCAB]) for k in range(tk.PLAN_BARS)}
_LIKE = np.array([int(v) if k == "like" and v != "new" else -1 for k, v in zip(_KIND, _VALUE)])
_VOICE = np.array([tk.VOICES.index(k) if k in tk.VOICES else -1 for k in _KIND])


MAX_BATCH = 40
# How models with cues bring melodies back. Tuned on one set of requests, checked on another.
STEADY, RETURNS = 0.6, 1.5
# Labels whose effect guidance exaggerates.
GUIDED = ("key", "energy", *tk.TRAITS, *tk.STORY)


class Grammar:
    """Tracks one song and says which tokens may come next, so output is always playable."""

    def __init__(self, bars: int, can_end: bool = False, extras: tuple[str, ...] = ()):
        self.bars, self.can_end, self.extras = bars, can_end, extras
        self.bar, self.position, self.voice, self.kind = 0, -1, -1, "start"

    def push(self, token: int) -> None:
        self.kind = _KIND[token]
        if self.kind == "BAR":
            self.bar, self.position, self.voice = self.bar + 1, -1, -1
        elif self.kind == "pos":
            self.position, self.voice = _POSITION[token], -1
        elif self.kind in tk.VOICES:
            self.voice = _VOICE[token]

    @property
    def done(self) -> bool:
        return self.kind == "EOS"

    def allowed(self) -> np.ndarray:
        if self.kind == "start":
            return _IS["BAR"]
        if self.kind in tk.VOICES:
            return _IS["dur"]
        if self.kind == "BAR" and "plan" in self.extras:
            return _AT[(self.bar - 1) % tk.PLAN_BARS]
        if self.kind == "at":
            back = (self.bar - 1 - _LIKE) % tk.PLAN_BARS
            return _IS["like"] & ((_LIKE < 0) | ((back > 0) & (back < self.bar)))
        if self.kind == "like" and "chords" in self.extras:
            return _IS["chord"]
        later_voice = _VOICE > self.voice
        if self.kind == "timbre":
            return later_voice & ~_IS["tr"]
        # The last voice is noise, so a timbre can only follow while some voice is left to play it.
        note = later_voice | (_IS["timbre"] if self.voice < 3 else False)
        if self.kind == "pos":
            return note
        move = _POSITION > self.position
        end = _IS["EOS"] if self.bar >= self.bars else _IS["BAR"]
        if self.can_end and self.kind == "dur":
            end = end | _IS["EOS"]
        return (move if self.kind in ("BAR", "like", "chord") else move | note) | end


@torch.no_grad()
def generate(
    model: ChipClimber,
    controls: list[dict[str, str]],
    bars: int = 16,
    temperature: float = 1.1,
    top_p: float = 0.98,
    seed: int | None = None,
    guidance: float = 2.5,
    steady: float | None = None,
    returns: float | None = None,
    batch: int = MAX_BATCH,
) -> list[list[int]]:
    """Generate one song per entry in `controls`, as a batch.

    With guidance above 1 the model also predicts without the labels in GUIDED, and the
    difference those labels make is exaggerated by that factor.

    `steady` is a calmer temperature, without guidance, for bars that are meant to return.
    The plan itself is then drawn at temperature 1, without guidance.
    `returns` multiplies the odds that a bar is planned to return.
    Models with cues use STEADY and RETURNS unless told otherwise.
    """
    device = model.embed.weight.device
    if model.cue is not None:
        steady = STEADY if steady is None else steady
        returns = RETURNS if returns is None else returns
    if seed is not None:
        torch.manual_seed(seed)
    if len(controls) > batch:  # large batches have crashed experimental GPU builds
        parts = [controls[i : i + batch] for i in range(0, len(controls), batch)]
        return [
            s
            for p in parts
            for s in generate(model, p, bars, temperature, top_p, None, guidance, steady, returns)
        ]
    extras, size = tuple(model.config.extras), model.config.vocab
    songs = [tk.encode_controls(c, extras=extras) for c in controls]
    grammars = [Grammar(bars, extras=extras) for _ in songs]
    recalls = [Recall() for _ in songs]
    cue = None  # nothing returns before the first bar
    cache = model.new_cache()
    tokens = torch.tensor(songs, device=device)
    if guidance != 1:
        plain = [{k: v for k, v in c.items() if k not in GUIDED} for c in controls]
        plain = torch.tensor([tk.encode_controls(c, extras=extras) for c in plain], device=device)
        tokens = torch.cat([tokens, plain])
    while not all(g.done for g in grammars) and len(songs[0]) < model.config.context:
        logits = model(tokens, cache, cue)[:, -1].float()
        if guidance != 1:
            asked, plain = logits.log_softmax(-1).chunk(2)
            logits = plain + guidance * (asked - plain)
        logits = logits / max(temperature, 1e-4)
        if steady is not None:
            comes_back = torch.from_numpy(_LIKE[:size] >= 0).to(device)
            calm = asked if guidance != 1 else logits * max(temperature, 1e-4)
            for i, (grammar, recall) in enumerate(zip(grammars, recalls)):
                if grammar.kind == "at":
                    logits[i] = calm[i] + math.log(returns or 1) * comes_back
                elif recall.source is not None:
                    logits[i] = calm[i] / steady
        mask = np.stack([_IS["PAD"] if g.done else g.allowed() for g in grammars])
        logits[~torch.from_numpy(mask[:, :size]).to(device)] = -torch.inf
        ordered, order = logits.softmax(-1).sort(descending=True)
        ordered[ordered.cumsum(-1) - ordered > top_p] = 0
        chosen = order.gather(1, torch.multinomial(ordered, 1))
        cue = []
        for song, grammar, recall, token in zip(songs, grammars, recalls, chosen[:, 0].tolist()):
            song.append(token)
            cue.append([recall.push(token)])
            if not grammar.done:
                grammar.push(token)
        cue = torch.tensor(cue, device=device)
        if guidance == 1:
            tokens = chosen
        else:
            tokens, cue = torch.cat([chosen, chosen]), torch.cat([cue, cue])
    return [[t for t in song if t != tk.ID["PAD"]] for song in songs]


def random_controls(count: int, seed: int = 0) -> list[dict[str, str]]:
    """Every label drawn independently, so a match cannot be a side effect of another label."""
    rng = np.random.default_rng(seed)
    choices = {name: names for name, (_, names) in tk.TRAITS.items()}
    choices |= {"scene": tk.SCENES[1:], "energy": tk.ENERGIES}
    choices["key"] = [f"{tonic}_{mode}" for mode in tk.MODES for tonic in range(12)]
    return [
        {k: str(rng.choice(v)) for k, v in choices.items()} | {"tempo": "8", "length": "long"}
        for _ in range(count)
    ]


def adherence(controls: list[dict[str, str]], songs: list[list[int]]) -> dict[str, float]:
    """How often does a generated song have what was asked for?"""
    decoded = [tk.decode(song) for song in songs]
    report: dict[str, float] = {}
    keys = [tk.key_of(s.notes) for s in decoded]
    report["key_correct (chance 0.04)"] = np.mean([k == c["key"] for k, c in zip(keys, controls)])
    modes = [k.split("_")[1] == c["key"].split("_")[1] for k, c in zip(keys, controls)]
    report["mode_correct (chance 0.50)"] = np.mean(modes)
    traits = [tk.traits_of(s.notes, k) for s, k in zip(decoded, keys)]
    for name in tk.TRAITS:
        right = [t[name] == c[name] for t, c in zip(traits, controls)]
        report[f"{name}_correct (chance 0.33)"] = np.mean(right)
    for energy in tk.ENERGIES:
        rates = [
            len(s.notes) / (max(n.end for n in s.notes) * s.step / 120)
            for s, c in zip(decoded, controls)
            if c["energy"] == energy and s.notes
        ]
        report[f"notes_per_second_{energy}"] = float(np.mean(rates))
    return report


def _phrases(tokens: list[int], length: int = 12) -> set[tuple]:
    """Runs of melody as (interval, time gap) pairs, so transposed copies still match."""
    found = set()
    notes = tk.decode([int(t) for t in tokens]).notes
    for voice in ("p1", "p2"):
        own = [n for n in notes if n.voice == voice]
        moves = [(b.pitch - a.pitch, b.start - a.start) for a, b in itertools.pairwise(own)]
        for i in range(len(moves) - length + 1):
            phrase = tuple(moves[i : i + length])
            if len({interval for interval, _ in phrase}) >= 4:  # skip trills and repeated notes
                found.add(phrase)
    return found


def originality(root: Path, songs: list[list[int]]) -> dict[str, float]:
    """Share of 13-note melodic phrases that also occur in training, next to a human baseline."""
    known = set().union(*(_phrases(s) for s in data.load_split(root, "train")))

    def copied(items) -> list[float]:
        sets = [p for p in map(_phrases, items) if p]
        return [len(p & known) / len(p) for p in sets]

    ours, human = copied(songs), copied(data.load_split(root, "test"))
    return {
        "generated_mean": float(np.mean(ours)),
        "generated_worst": float(np.max(ours)),
        "unseen_games_mean": float(np.mean(human)),
        "unseen_games_worst": float(np.max(human)),
    }
