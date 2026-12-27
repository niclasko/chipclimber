"""Score how well a song holds together, with simple music theory calibrated on real NES songs.

Every measure has a comfortable range, taken from real songs. A song loses points on either side of
it, so both chaos and endless repetition score badly.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import data
from . import tokenizer as tk

BARS = 16
BAR = tk.UNITS_PER_BAR
MEASURES = {
    "theme": "melody bars that resemble an earlier bar",
    "form": "how much bars match 4 or 8 bars earlier, compared with other distances",
    "static": "longest stretch of nearly identical bars",
    "new_ideas": "bars in the second half unlike anything before",
    "breath": "bars where the lead melody rests or holds a note at the end",
    "clash": "beats where two voices are a semitone apart",
    "off_key": "note time outside the scale",
    "bass_moves": "bars whose bass note differs from the bar before",
    "leap": "average jump between melody notes",
    "pitches": "different melody notes",
    "stuck": "melody notes that belong to a short loop of 1 to 3 notes",
    "line": "how smooth the melody is, compared with the same notes in random order",
    "motif": "four-note figures that return, wherever they start",
    "harmony": "how much fewer different notes a bar has than random bars from the same song",
    "dissonance": "time in which voices rub against each other",
    "groove": "how much the rhythm of a bar matches the bar before",
}
_WIDTH_FLOOR = 0.05
GOALS = ("theme", "motif")  # melodies that come back
GOAL_WEIGHT = 5.0
SPOILS = ("scrambled notes", "mixed songs", "one bar forever")


def _overlap(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _harmony(notes: list[tk.Note], count: int) -> float:
    """Real bars settle on a chord, so they use fewer different notes than chance would give."""
    classes = [[] for _ in range(count)]
    for n in notes:
        if n.voice != "no":
            classes[n.start // BAR].append(n.pitch % 12)
    everything = np.array([c for bar in classes for c in bar])
    share = np.bincount(everything, minlength=12) / len(everything)
    ratios = [len(set(b)) / (1 - (1 - share) ** len(b)).sum() for b in classes if len(b) > 1]
    return float(np.mean(ratios)) if ratios else 1.0


def measure(tokens) -> np.ndarray | None:
    """One value per entry in MEASURES for the first 16 bars, or None if there is too little music."""
    notes = [n for n in tk.decode([int(t) for t in tokens]).notes if n.start < BARS * BAR]
    pulses = {v: [n for n in notes if n.voice == v] for v in ("p1", "p2")}
    count = 1 + max((n.start for n in notes), default=0) // BAR
    if count < 8 or max(map(len, pulses.values())) < 16:
        return None
    busy = [own for own in pulses.values() if len(own) >= 16]
    lead = max(busy, key=lambda own: np.mean([n.pitch for n in own]))

    tunes = [set() for _ in range(count)]
    rhythms = [set() for _ in range(count)]
    for n in notes:
        bar, at = divmod(n.start, BAR)
        rhythms[bar].add((n.voice, at))
        if n.voice in pulses:
            tunes[bar].add((n.voice, at, n.pitch))
    tunes = [frozenset(t) for t in tunes]
    alike = np.array([[_overlap(a, b) for b in tunes] for a in tunes])
    best = np.array([alike[i, :i].max() for i in range(1, count)])

    def at_lag(*lags: int) -> float:
        return float(np.mean([alike[i, i - lag] for lag in lags for i in range(lag, count)]))

    run = longest = 0
    for i in range(1, count):
        run = run + 1 if alike[i, i - 1] > 0.8 else 0
        longest = max(longest, run)

    ends = [0] * count
    for n in lead:
        ends[n.start // BAR] += n.start % BAR >= BAR - 8
    sounding = np.zeros((3, count * BAR), dtype=int)
    for n in notes:
        if n.voice != "no":
            sounding[tk.VOICES.index(n.voice), n.start : n.end] = n.pitch
    beats = sounding[:, ::8]
    clashes = [
        any((a - b) % 12 in (1, 11) for a, b in itertools.combinations(chord[chord > 0], 2))
        for chord in beats.T
        if (chord > 0).sum() > 1
    ]
    key = tk.key_of(notes)
    tonic, mode = key.split("_")
    weights = tk._pitch_weights(notes)
    inside = sum(weights[(int(tonic) + step) % 12] for step in tk._SCALES[mode])
    bass = [
        next((p % 12 for p in sounding[2, i * BAR : i * BAR + 8] if p), -1) for i in range(count)
    ]
    pitches = [n.pitch for n in lead]
    leaps = np.abs(np.diff(pitches))
    loops = np.zeros(len(pitches), dtype=bool)
    for period in (1, 2, 3):
        span = 4 * period  # four times the same thing in a row
        for i in range(len(pitches) - span + 1):
            piece = pitches[i : i + span]
            if piece == piece[:period] * 4:
                loops[i : i + span] = True
    spread = np.abs(np.subtract.outer(pitches, pitches)).sum() / (len(pitches) * (len(pitches) - 1))
    figures = [
        tuple(
            (b.pitch - a.pitch, b.start - a.start) for a, b in itertools.pairwise(lead[i : i + 4])
        )
        for i in range(len(lead) - 3)
    ]
    figures = [f for f in figures if len({interval for interval, _ in f}) > 1]
    seen = Counter(figures)
    sharing = [
        (chord[i] - chord[j]) % 12
        for chord in sounding.T
        for i, j in ((0, 1), (0, 2), (1, 2))
        if chord[i] and chord[j]
    ]
    grooves = [_overlap(frozenset(a), frozenset(b)) for a, b in itertools.pairwise(rhythms)]
    return np.array(
        [
            best.mean(),
            at_lag(4, 8 if count > 8 else 4) - at_lag(1, 2, 3, 5, 6, 7),
            longest / (count - 1),
            np.mean(best[count // 2 - 1 :] < 0.3),
            np.mean([e <= 1 for e in ends]),
            np.mean(clashes) if clashes else 0.0,
            1 - inside / max(1, weights.sum()),
            np.mean([a != b for a, b in itertools.pairwise(bass)]),
            np.minimum(leaps, 12).mean() / 12,
            min(len(set(pitches)), 24) / 24,
            loops.mean(),
            leaps.mean() / spread if spread else 0.0,
            np.mean([seen[f] > 1 for f in figures]) if figures else 0.0,
            _harmony(notes, count),
            np.mean(np.isin(sharing, (1, 2, 6, 10, 11))) if sharing else 0.0,
            np.mean(grooves),
        ]
    )


class Taste:
    """The comfortable range of every measure, and how much each one counts."""

    def __init__(self, low, high, weights=None):
        self.low, self.high = np.asarray(low), np.asarray(high)
        self.weights = np.ones(len(MEASURES)) if weights is None else np.asarray(weights)

    @classmethod
    def from_songs(cls, songs) -> Taste:
        table = np.array([m for m in map(measure, songs) if m is not None])
        taste = cls(*np.quantile(table, [0.2, 0.8], axis=0))
        # Many real songs have no clear theme, but that is what we are after, so aim higher there.
        goals = [list(MEASURES).index(name) for name in GOALS]
        taste.low[goals] = np.quantile(table[:, goals], 0.4, axis=0)
        # Spoiled songs show which measures separate music from noise.
        rng = np.random.default_rng(1)
        some = [songs[i] for i in rng.permutation(len(songs))[:300]]
        some = [s for s in some if measure(s) is not None]
        pairs = [(measure(s), measure(spoil(s, how, some, rng))) for how in SPOILS for s in some]
        taste.learn([pair for pair in pairs if pair[1] is not None])
        # Spoiled songs are not the only way to be dull, so every measure keeps a say.
        taste.weights = np.maximum(taste.weights, 0.5)
        taste.weights[goals] = GOAL_WEIGHT
        return taste

    def points(self, values: np.ndarray) -> np.ndarray:
        """1 inside the comfortable range, falling towards 0 outside it."""
        outside = np.maximum(self.low - values, 0) + np.maximum(values - self.high, 0)
        return np.exp(-outside / np.maximum(self.high - self.low, _WIDTH_FLOOR))

    def score(self, values: np.ndarray | None) -> float:
        if values is None:
            return 0.0
        return float(self.points(values) @ self.weights / self.weights.sum())

    def learn(self, choices: list[tuple[np.ndarray, np.ndarray]], caution: float = 4.0) -> None:
        """Fit the weights to (preferred, other) measures, staying near the current weights.

        A higher `caution` needs more evidence before a weight moves.
        """
        gaps = np.array([self.points(a) - self.points(b) for a, b in choices])
        start = weights = self.weights / self.weights.mean()
        for _ in range(3000):
            wrong = 1 / (1 + np.exp(gaps @ weights))
            slope = caution * (weights - start) - gaps.T @ wrong
            weights = np.maximum(weights - 0.002 * slope, 0)
        self.weights = weights

    def save(self, path: Path) -> None:
        fields = {"low": self.low, "high": self.high, "weights": self.weights}
        table = {k: dict(zip(MEASURES, np.round(v, 4).tolist())) for k, v in fields.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Taste:
        table = json.loads(path.read_text(encoding="utf-8"))
        return cls(*([table[k][m] for m in MEASURES] for k in ("low", "high", "weights")))


def normal_taste(root: Path, out: Path) -> Taste:
    """What is normal in real songs. Takes half a minute the first time, then comes from a file."""
    path = out / "taste.json"
    if not path.exists():
        print("Learning what is normal in real songs...", flush=True)
        Taste.from_songs(data.load_split(root, "train")).save(path)
    return Taste.load(path)


def agreement(taste: Taste, choices: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Share of choices the score would also have made."""
    return float(np.mean([taste.score(a) > taste.score(b) for a, b in choices]))


def spoil(song, how: str, others: list, rng: np.random.Generator) -> list[int]:
    """A deliberately bad version of a real song, to check that the score notices."""
    source = tk.decode([int(t) for t in song])
    notes = [n for n in source.notes if n.start < BARS * BAR]
    if how == "scrambled notes":
        for voice in ("p1", "p2", "tr"):
            own = [n for n in notes if n.voice == voice]
            for n, pitch in zip(own, rng.permutation([n.pitch for n in own])):
                n.pitch = int(pitch)
    elif how == "mixed songs":
        notes = []
        for bar in range(BARS):
            donor = tk.decode([int(t) for t in others[rng.integers(len(others))]]).notes
            for n in donor:
                if n.start // BAR == bar:
                    notes.append(n)
    elif how == "one bar forever":
        first = [n for n in notes if BAR <= n.start < 2 * BAR]
        notes = [
            tk.Note(n.voice, n.start + shift, n.end + shift, n.pitch, n.volume, n.duty, n.envelope)
            for shift in range(0, BARS * BAR, BAR)
            for n in first
        ]
    return tk.encode(tk.Song(notes, source.step, source.controls))


def check(root: Path, taste: Taste, limit: int = 150) -> dict[str, float]:
    """How often a real song from an unseen game beats its spoiled version. 0.5 is guessing."""
    rng = np.random.default_rng(0)
    songs = [s for s in data.load_split(root, "test") if measure(s) is not None][:limit]
    report = {}
    for how in SPOILS:
        wins = []
        for song in songs:
            values = measure(spoil(song, how, songs, rng))
            if values is not None:
                wins.append(taste.score(measure(song)) > taste.score(values))
        report[how] = float(np.mean(wins))
    return report
