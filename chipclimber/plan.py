"""Notes a model writes to itself: which bar comes back, which chord it stands on, and what a song is like.

    BAR at_5 like_1 chord_9_minor pos_0 ...

`at` numbers the bars. `like` says which earlier bar this one resembles, or that it is a new idea.
All of it is worked out from the notes, so any song can be annotated.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from . import tokenizer as tk

ALIKE = 0.5  # share of melody notes two bars must have in common
CHORDS = {"major": (0, 4, 7), "minor": (0, 3, 7)}
# Each splits the training songs into roughly equal thirds.
LIMITS = {
    "theme": (0.13, 0.37),
    "bass": (0.42, 0.75),
    "rhythm": (0.04, 0.165),
    "build": (0.84, 1.01),
}


def melody_bars(notes: list[tk.Note], count: int) -> list[frozenset]:
    bars = [set() for _ in range(count)]
    for n in notes:
        if n.voice in ("p1", "p2"):
            bar, at = divmod(int(n.start), tk.UNITS_PER_BAR)
            bars[bar].add((n.voice, at, n.pitch))
    return [frozenset(b) for b in bars]


def sources(bars: list[frozenset]) -> tuple[list[int | None], list[float]]:
    """For every bar the earlier bar it resembles most, if any, and how much."""
    found, degree = [], []
    for i, bar in enumerate(bars):
        best, source = 0.0, None
        for j in range(i - 1, max(-1, i - tk.PLAN_BARS), -1):
            same = len(bar & bars[j]) / len(bar | bars[j]) if bar and bars[j] else 0.0
            if same > best:
                best, source = same, j
        found.append(source if best >= ALIKE else None)
        degree.append(best)
    return found, degree


def chord_of(weights: np.ndarray, bass: int | None) -> str:
    """The major or minor chord that covers a bar best, with the bass note as a strong hint."""
    total = weights.sum()
    if total <= 0 or np.count_nonzero(weights) < 2:
        return "none"
    best, name = 0.0, "none"
    for mode, steps in CHORDS.items():
        for root in range(12):
            tones = weights[[(root + s) % 12 for s in steps]]
            fit = tones.sum() / total + 0.15 * (bass == root) - 0.1 * (tones[1] == 0)
            if fit > best:
                best, name = fit, f"{root}_{mode}"
    return name if best >= 0.6 else "none"


def chords(notes: list[tk.Note], count: int) -> list[str]:
    weights, bass = np.zeros((count, 12)), {}
    for n in notes:
        if n.voice == "no":
            continue
        bar = int(n.start) // tk.UNITS_PER_BAR
        weights[bar, n.pitch % 12] += min(16, n.end - n.start)
        if n.voice == "tr" and bar not in bass:
            bass[bar] = n.pitch % 12
    return [chord_of(weights[i], bass.get(i)) for i in range(count)]


def story_values(notes: list[tk.Note], degree: list[float], count: int) -> dict[str, float]:
    bass = {}
    for n in notes:
        if n.voice == "tr":
            bass.setdefault(int(n.start) // (tk.UNITS_PER_BAR // 2), n.pitch % 12)
    steps = [bass[i] != bass[i - 1] for i in bass if i - 1 in bass]
    pulses = [n for n in notes if n.voice in ("p1", "p2")]
    # Offbeat notes start between beats and sound across the next one.
    across = [n.start % 8 != 0 and n.start % 8 + n.end - n.start > 8 for n in pulses]
    half = count * tk.UNITS_PER_BAR / 2
    early = sum(n.start < half for n in notes)
    return {
        "theme": float(np.mean(degree[1:])) if count > 1 else 0.0,
        "bass": float(np.mean(steps)) if steps else 0.0,
        "rhythm": float(np.mean(across)) if across else 0.0,
        "build": (len(notes) - early + 1) / (early + 1),
    }


def story_of(notes: list[tk.Note]) -> dict[str, str]:
    count = 1 + int(max(n.start for n in notes)) // tk.UNITS_PER_BAR
    _, degree = sources(melody_bars(notes, count))
    values = story_values(notes, degree, count)
    return {name: tk.bucket(values[name], LIMITS[name], names) for name, names in tk.STORY.items()}


def annotate(tokens, extras: tuple[str, ...]) -> np.ndarray:
    """A song with the extra tokens put in."""
    tokens = [int(t) for t in tokens]
    notes = tk.decode(tokens).notes
    count = tokens.count(tk.ID["BAR"])
    notes = [n for n in notes if n.start < count * tk.UNITS_PER_BAR]
    found, _ = sources(melody_bars(notes, count))
    names = chords(notes, count) if "chords" in extras else []
    result = tokens[: tk.PREFIX_LENGTH]
    if "labels" in extras:
        story = story_of(notes) if notes else {}
        result += [tk.ID[f"{name}_{story.get(name, 'any')}"] for name in tk.STORY]
    bar = -1
    for token in tokens[tk.PREFIX_LENGTH :]:
        result.append(token)
        if token == tk.ID["BAR"]:
            bar += 1
            source = found[bar]
            result.append(tk.ID[f"at_{bar % tk.PLAN_BARS}"])
            result.append(tk.ID["like_new" if source is None else f"like_{source % tk.PLAN_BARS}"])
            if names:
                result.append(tk.ID[f"chord_{names[bar]}"])
    return np.array(result, dtype=np.int16)


def annotate_all(songs: list[np.ndarray], extras: tuple[str, ...]) -> list[np.ndarray]:
    if not extras:
        return songs
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 1)) as pool:
        return list(pool.map(partial(annotate, extras=tuple(extras)), songs, chunksize=32))


def _places() -> tuple[list[str], list[int]]:
    """The kind of every token, and where within a bar it belongs."""
    kinds, order = [], []
    for token in tk.VOCAB:
        kind, _, value = token.partition("_")
        kinds.append(kind)
        before = {"BAR": -4, "at": -3, "like": -2, "chord": -1}
        order.append(32 * int(value) if kind == "pos" else before.get(kind, 0))
    return kinds, order


_KIND, _ORDER = _places()
NO_CUE = tk.ID["PAD"]


class Recall:
    """While a bar is meant to return, points at what came next in the bar it returns to."""

    def __init__(self):
        self.bars, self.source, self.next = [], None, 0
        self.place = self.position = 0
        self.voice = -1

    def push(self, token: int) -> int:
        """Take the token just written and return the cue for the one after it."""
        kind = _KIND[token]
        if kind in ("BOS", "CONT", "EOS"):
            self.__init__()
            return NO_CUE
        if kind == "BAR":
            self.bars.append([])
            self.source, self.next, self.voice = None, 0, -1
        if not self.bars:
            return NO_CUE
        if kind == "pos":
            self.place = self.position = _ORDER[token]
            self.voice = -1
        elif kind == "timbre":
            self.place = self.position + 4 * self.voice + 5
        elif kind in tk.VOICES:
            self.voice = tk.VOICES.index(kind)
            self.place = self.position + 4 * self.voice + 3
        elif kind == "dur":
            self.place = self.position + 4 * self.voice + 4
        else:
            self.place = _ORDER[token]
        self.bars[-1].append((self.place, token))
        if kind == "like" and tk.VOCAB[token] != "like_new":
            now = len(self.bars) - 1
            source = now - (now - (token - _LIKE)) % tk.PLAN_BARS
            self.source = self.bars[source] if 0 <= source < now else None
        if self.source is None:
            return NO_CUE
        while self.next < len(self.source) and self.source[self.next][0] <= self.place:
            self.next += 1
        return self.source[self.next][1] if self.next < len(self.source) else tk.ID["BAR"]


def cues(rows: list[list[int]]) -> list[list[int]]:
    result = []
    for row in rows:
        recall = Recall()
        result.append([recall.push(token) for token in row])
    return result


_AT, _LIKE, _NEW = tk.ID["at_0"], tk.ID["like_0"], tk.ID["like_new"]


def renumber(song: np.ndarray) -> np.ndarray:
    """After cutting off the start: count bars from 0 again, and forget bars that are gone."""
    song = song.copy()
    at = np.flatnonzero((song >= _AT) & (song < _AT + tk.PLAN_BARS))
    if len(at) == 0:
        return song
    old = song[at] - _AT
    song[at] = _AT + np.arange(len(at)) % tk.PLAN_BARS
    for index, (where, number) in enumerate(zip(at, old, strict=True)):
        if where + 1 >= len(song) or song[where + 1] < _LIKE:
            continue
        distance = (int(number) - int(song[where + 1] - _LIKE)) % tk.PLAN_BARS
        source = index - distance
        song[where + 1] = _LIKE + source % tk.PLAN_BARS if source >= 0 else _NEW
    return song


def overview(songs: list[list[int]]) -> dict[str, float]:
    """How well songs keep to their own plan."""
    kept, planned, right, named = defaultdict(list), [], [], []
    for song in songs:
        notes = tk.decode(song).notes
        count = song.count(tk.ID["BAR"])
        bars = melody_bars([n for n in notes if n.start < count * tk.UNITS_PER_BAR], count)
        real = chords(notes, count) if count else []
        bar = -1
        for token in song:
            kind, _, value = tk.VOCAB[token].partition("_")
            if kind == "BAR":
                bar += 1
            elif kind == "like":
                planned.append(value != "new")
                if value != "new":
                    source = bar - (bar - int(value)) % tk.PLAN_BARS
                    a, b = bars[bar], bars[source]
                    kept["same"].append(len(a & b) / len(a | b) if a or b else 0.0)
            elif kind == "chord" and value != "none":
                named.append(value)
                right.append(real[bar] == value)
    return {
        "bars planned to return": float(np.mean(planned)) if planned else 0.0,
        "how alike they became": float(np.mean(kept["same"])) if kept["same"] else 0.0,
        "chords played as planned": float(np.mean(right)) if right else 0.0,
    }
