"""The training songs as a browsable collection: facts for the web page, music only on this machine."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from . import tokenizer as tk

FIELDS = ("scene", "mode", "tempo", "energy", "register", "drums", "touch")
TRAINED, HELD_OUT, LEFT_OUT = 2, 1, 0


def _describe(path: Path) -> tuple[str, list[str], bool, tuple] | None:
    song = tk.load_song(path, min_confidence=0)
    if song is None:
        return None
    controls = song.controls | {"mode": song.controls["key"].split("_")[1]}
    usable = tk.load_song(path) is not None
    body = tuple(tk.encode(song)[tk.PREFIX_LENGTH :]) if usable else ()
    return path.stem, [controls[name] for name in FIELDS], usable, body


def write_collection(root: Path, target: Path) -> tuple[int, int]:
    """Titles and measured traits only. No notes, so nothing here can be played back."""
    games: dict[str, list] = {}
    for split in ("train", "valid", "test"):
        files, seen = sorted((root / "nesmdb_midi" / split).glob("*.mid")), set()
        with ProcessPoolExecutor(max_workers=8) as pool:
            for described in pool.map(_describe, files, chunksize=16):
                if described is None:
                    continue
                name, values, usable, body = described
                used = usable and body not in seen
                seen.add(body)
                status = (TRAINED if split == "train" else HELD_OUT) if used else LEFT_OUT
                game, title = tk.split_title(name)
                games.setdefault(game, []).append([name, title or "Untitled", status, *values])
    ordered = dict(sorted(games.items(), key=lambda item: item[0].lower()))
    data = {"fields": FIELDS, "games": ordered}
    target.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return len(games), sum(map(len, games.values()))


@cache
def _files(root: Path) -> dict[str, Path]:
    return {path.stem: path for path in (root / "nesmdb_midi").glob("*/*.mid")}


def original(root: Path, name: str) -> list[list[float]] | None:
    """One song's notes with their exact timing in frames, for listening on this computer."""
    path = _files(root).get(name)
    if path is None:
        return None
    return [
        [tk.VOICES.index(n.voice), n.start, n.end - n.start, n.pitch, n.volume, n.duty, n.envelope]
        for n in tk.read_midi(path)
        if n.end > n.start
    ]
