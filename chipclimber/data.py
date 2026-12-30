"""Download NES-MDB, tokenize it, and serve augmented training batches."""

from __future__ import annotations

import json
import os
import tarfile
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import tokenizer as tk
from .plan import annotate_all, renumber

DATASET_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1w2uo1Cmio4gz6nGUhZOtzF54kPkoKyo7&export=download&confirm=t"
)
SPLITS = ("train", "valid", "test")
MAX_SONG_TOKENS = 6000  # very long files are the same loop over and over


def download(root: Path) -> Path:
    midi = root / "nesmdb_midi"
    if midi.exists():
        return midi
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "nesmdb_midi.tar.gz"
    if not archive.exists():
        print("Downloading NES-MDB (13 MB)...")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(DATASET_URL, partial)
        partial.replace(archive)
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    return midi


def _tokenize(path: Path) -> tuple[str, list[int] | None]:
    song = tk.load_song(path)
    return path.stem, tk.encode(song) if song else None


def prepare(root: Path) -> dict[str, int]:
    """Tokenize every split into <root>/tokens.npz and summarise each game's typical controls."""
    midi = download(root)
    arrays, counts = {}, {}
    games: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        for split in SPLITS:
            songs, seen = [], set()
            files = sorted((midi / split).glob("*.mid"))
            for name, tokens in pool.map(_tokenize, files, chunksize=8):
                body = tuple(tokens[tk.PREFIX_LENGTH :]) if tokens else ()
                if not body or body in seen:
                    continue
                seen.add(body)
                songs.append(np.array(tokens[:MAX_SONG_TOKENS], dtype=np.int16))
                if split == "train":
                    for token in tokens[1 : tk.PREFIX_LENGTH]:
                        key, _, value = tk.VOCAB[token].partition("_")
                        if key == "key":
                            key, value = "mode", value.split("_")[1]
                        games[tk.split_title(name)[0]][key][value] += 1
            arrays[f"{split}_tokens"] = np.concatenate(songs)
            arrays[f"{split}_lengths"] = np.array([len(s) for s in songs], dtype=np.int32)
            counts[split] = len(songs)
            total = len(arrays[f"{split}_tokens"])
            print(f"{split}: kept {len(songs)} of {len(files)} files, {total:,} tokens")
    np.savez_compressed(root / "tokens.npz", **arrays)
    profiles = {
        game: {k: c.most_common(1)[0][0] for k, c in keys.items() if k != "length"}
        for game, keys in sorted(games.items())
        if sum(keys["mode"].values()) >= 3
    }
    (root / "games.json").write_text(json.dumps(profiles, indent=1), encoding="utf-8")
    return counts


def load_split(root: Path, split: str) -> list[np.ndarray]:
    data = np.load(root / "tokens.npz")
    return np.split(data[f"{split}_tokens"], np.cumsum(data[f"{split}_lengths"])[:-1])


class Batches:
    """Endless packed batches with random crops, transposition, tempo jitter and tag dropout."""

    def __init__(
        self,
        songs: list[np.ndarray],
        context: int,
        batch: int,
        seed: int = 0,
        augment: bool = True,
        extras: tuple[str, ...] = (),
    ):
        songs = annotate_all(songs, extras)
        self.controls = tk.controls_for(extras)
        self.prefix, self.planned = 1 + len(self.controls), "plan" in extras
        self.songs, self.context, self.batch, self.augment = songs, context, batch, augment
        self.rng = np.random.default_rng(seed)
        weights = np.array([min(len(s), context) for s in songs], dtype=float)
        self.weights = weights / weights.sum()
        self.ranges = {
            voice: (tk.ID[f"{voice}_{low}"], tk.ID[f"{voice}_{high}"])
            for voice, (low, high) in tk.PITCH_RANGE.items()
            if voice != "no"
        }

    def _crop(self, song: np.ndarray) -> np.ndarray:
        if len(song) <= self.context or self.rng.random() < 0.4:
            return song[: self.context + 1]
        bars = np.flatnonzero(song == tk.ID["BAR"])
        start = self.rng.choice(bars[bars < len(song) - self.context // 2])
        head = song[: self.prefix].copy()
        if start > self.prefix:
            head[0] = tk.ID["CONT"]
        piece = np.concatenate([head, song[start : start + self.context + 1 - len(head)]])
        return renumber(piece) if self.planned and start > self.prefix else piece

    def _augment(self, song: np.ndarray) -> np.ndarray:
        song = song.copy()
        low, high, masks = -6, 6, []
        for first, last in self.ranges.values():
            mask = (song >= first) & (song <= last)
            if mask.any():
                masks.append(mask)
                low, high = max(low, first - song[mask].min()), min(high, last - song[mask].max())
        shift = self.rng.integers(low, high + 1)
        for mask in masks:
            song[mask] += shift
        self._shift_chords(song, shift)
        self._relabel(song, shift)
        return song

    def _shift_chords(self, song: np.ndarray, shift: int) -> None:
        first = tk.ID["chord_0_major"]
        chords = (song >= first) & (song < first + 24)
        mode, root = np.divmod(song[chords] - first, 12)
        song[chords] = first + 12 * mode + (root + shift) % 12

    def _relabel(self, song: np.ndarray, shift: int) -> None:
        """Keep key and register true after a transposition, and hide some labels at random."""
        at = {name: i for i, name in enumerate(self.controls, start=1)}
        first = tk.ID["key_0_major"]
        mode, tonic = divmod(int(song[at["key"]]) - first, 12)
        song[at["key"]] = first + 12 * mode + (tonic + shift) % 12
        pitches = []
        for voice in ("p1", "p2"):
            low, high = self.ranges[voice]
            own = song[(song >= low) & (song <= high)]
            pitches.append(own - low + tk.PITCH_RANGE[voice][0])
        pitches = np.concatenate(pitches)
        if len(pitches):
            name = tk.bucket(pitches.mean(), *tk.TRAITS["register"])
            song[at["register"]] = tk.ID[f"register_{name}"]
        slowest = tk.ID["tempo_0"]
        tempo = song[at["tempo"]] + self.rng.integers(-1, 2)
        song[at["tempo"]] = np.clip(tempo, slowest, slowest + tk.TEMPOS - 1)
        for name in ("scene", "key", "energy", *tk.TRAITS, *self.controls[len(tk.CONTROLS) :]):
            if self.rng.random() < (0.3 if name in tk.STORY else 0.12):
                song[at[name]] = tk.ID[f"{name}_any"]

    def __next__(self) -> np.ndarray:
        rows = np.empty((self.batch, self.context + 1), dtype=np.int64)
        for row in rows:
            filled = 0
            while filled < len(row):
                song = self._crop(self.songs[self.rng.choice(len(self.songs), p=self.weights)])
                song = self._augment(song) if self.augment else song
                piece = song[: len(row) - filled]
                row[filled : filled + len(piece)] = piece
                filled += len(piece)
        return rows

    def __iter__(self) -> Batches:
        return self
