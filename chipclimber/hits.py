"""Fine-tune the model on the best-loved tunes among its training songs, and test the result."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import data
from . import tokenizer as tk
from .collection import original
from .generate import _phrases, generate
from .model import load, pick_device, save
from .taste import MEASURES, Taste, measure
from .train import held_out_rows, loss_of, validate

HITS = Path(__file__).with_name("hits.txt")
COPY_LENGTH = 7  # intervals, so phrases of 8 notes


def write_json(path: Path, value) -> None:
    """All or nothing, so a sudden stop never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(value), encoding="utf-8")
    partial.replace(path)


def hit_list() -> list[tuple[str, list[str]]]:
    lines = HITS.read_text(encoding="utf-8").splitlines()
    rows = [line.split(" | ") for line in lines if line and not line.startswith("#")]
    return [(game, tunes.split("; ")) for game, tunes in rows]


def _plain(*names: str) -> tuple[str, ...]:
    return tuple("".join(c for c in name.lower() if c.isalnum()) for name in names)


def _training_files(root: Path, wanted: set[tuple]) -> list[tuple[tuple, Path]]:
    files = sorted((data.download(root) / "train").glob("*.mid"))
    named = ((_plain(*tk.split_title(path.stem)), path) for path in files)
    return [(name, path) for name, path in named if name in wanted]


def hit_songs(root: Path) -> list[np.ndarray]:
    """The listed tunes, from the training songs only, so unseen games stay unseen."""
    wanted = {_plain(game, tune) for game, tunes in hit_list() for tune in tunes}
    found, songs = set(), []
    for name, path in _training_files(root, wanted):
        if song := tk.load_song(path):
            found.add(name)
            songs.append(np.array(tk.encode(song)[: data.MAX_SONG_TOKENS]))
    for game, tune in sorted(wanted - found):
        print(f"Not usable, or not among the training songs: {game} {tune}")
    return songs


def play_hit(root: Path, game: str, tune: str) -> list[list[float]] | None:
    """A listed tune as it was, for listening on this computer."""
    if tune not in dict(hit_list()).get(game, []):
        return None
    files = _training_files(root, {_plain(game, tune)})
    return original(root, files[0][1].stem) if files else None


def tune(
    root: Path,
    checkpoint: Path,
    out: Path,
    steps: int = 300,
    batch: int = 8,
    lr: float = 3e-4,
    every: int = 25,
    seed: int = 0,
) -> Path:
    """Train a little more, with half of every batch from the hits and half from all songs."""
    status_file, target = out / "hits.json", out / "best.pt"
    for name in ("hits.json", "best.pt", "compare.json", "report.json"):
        (out / name).unlink(missing_ok=True)
    status = {"steps": steps, "log": [], "finished": False}
    write_json(status_file, status)
    torch.manual_seed(seed)
    device = pick_device()
    model, hits = load(checkpoint, device), hit_songs(root)
    context = model.config.context
    unseen = held_out_rows(root, "valid", context, device)
    familiar = data.Batches(hits, context, 32, seed=1, augment=False)
    familiar = torch.from_numpy(next(familiar)).to(device)
    half = batch // 2
    everything = data.Batches(data.load_split(root, "train"), context, batch - half, [seed, 0])
    favourites = data.Batches(hits, context, half, [seed, 1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)

    def check(step: int) -> None:
        row = {"step": step, "hits": validate(model, familiar), "unseen": validate(model, unseen)}
        status["log"].append(row | {"time": time.time()})
        write_json(status_file, status)
        print("step {step:4d}  loss on hits {hits:.4f}  unseen games {unseen:.4f}".format(**row))

    check(0)
    model.train()
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1, step / 20, 0.02 + 2 * (1 - step / steps))
        rows = np.concatenate([next(everything), next(favourites)])
        loss_of(model, torch.from_numpy(rows).to(device)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % every == 0 or step == steps:
            check(step)
    save(model, target, step=steps, valid=status["log"][-1]["unseen"])
    write_json(status_file, status | {"finished": True})
    return target


def requests(root: Path, count: int, seed: int) -> list[dict[str, str]]:
    """Label combinations that occur in real music, with some left open as they are on the web page."""
    rng = np.random.default_rng(seed)
    songs = data.load_split(root, "train")
    found = []
    while len(found) < count:
        prefix = songs[rng.integers(len(songs))][1 : tk.PREFIX_LENGTH]
        pairs = [tk.VOCAB[t].partition("_")[::2] for t in prefix]
        controls = {
            name: value
            for name, value in pairs
            if name in ("key", "tempo", "energy") or rng.random() < 0.5
        }
        found.append(controls | {"length": "long"})
    return found


def known_phrases(songs) -> set[tuple]:
    return set().union(*(_phrases(song, COPY_LENGTH) for song in songs))


def copied_share(song: list[int], known: set[tuple]) -> float:
    phrases = _phrases(song, COPY_LENGTH)
    return len(phrases & known) / len(phrases) if phrases else 0.0


def variety(groups: list[list[list[int]]]) -> float:
    """How different songs for the same request are: 1 means no melody bar in common."""

    def bars(song):
        found = defaultdict(set)
        for n in tk.decode(song).notes:
            if n.voice in ("p1", "p2"):
                found[n.start // tk.UNITS_PER_BAR].add(
                    (n.voice, n.start % tk.UNITS_PER_BAR, n.pitch)
                )
        return {frozenset(b) for b in found.values()}

    shared = []
    for group in groups:
        sets = [bars(song) for song in group]
        for i, a in enumerate(sets):
            shared += [len(a & b) / max(1, min(len(a), len(b))) for b in sets[:i]]
    return 1 - float(np.mean(shared))


def compare(
    root: Path, old: Path, new: Path, out: Path, taste: Taste, count: int = 60, each: int = 2
) -> dict[str, dict[str, float]]:
    """Old and new model on the same fresh requests and seeds. Also writes blind listening pairs."""
    wanted = requests(root, count, seed=999_001)
    controls = [c for c in wanted for _ in range(each)]
    known, hits = known_phrases(data.load_split(root, "train")), known_phrases(hit_songs(root))
    report, written = {}, {}
    for name, path in (("old", old), ("new", new)):
        model = load(path, pick_device())
        songs = written[name] = generate(model, controls, seed=7)
        tables = [measure(s) for s in songs]
        scores = np.array([taste.score(m) for m in tables])
        usable = np.array([m for m in tables if m is not None])
        copies = [copied_share(s, known) for s in songs]
        groups = [songs[i : i + each] for i in range(0, len(songs), each)]
        report[name] = {
            "score": scores.mean(),
            "score, weakest 10%": np.sort(scores)[: max(1, len(scores) // 10)].mean(),
            "variety": variety(groups),
            "copied phrases": np.mean(copies),
            "copied phrases, worst song": np.max(copies),
            "copied from the hits": np.mean([copied_share(s, hits) for s in songs]),
            "key as asked": np.mean(
                [tk.key_of(tk.decode(s).notes) == c["key"] for s, c in zip(songs, controls)]
            ),
            **{f"  {m}": v for m, v in zip(MEASURES, usable.mean(0))},
        }
        report[name] = {k: float(v) for k, v in report[name].items()}
    rng = np.random.default_rng(0)
    pairs = []
    for i, at in enumerate(rng.permutation(len(controls))[:16]):
        order = [str(n) for n in rng.permutation(["old", "new"])]
        songs = [written[name][at] for name in order]
        pairs.append({"id": i, "controls": controls[at], "songs": songs, "models": order})
    (out / "choices.jsonl").unlink(missing_ok=True)
    write_json(out / "compare.json", pairs)
    write_json(out / "report.json", report)
    return report


def tally(pairs: list[dict], choices: list[dict]) -> dict[str, int]:
    """Who won. When a pair was judged twice, the last answer counts."""
    answers = {row["id"]: row["choice"] for row in choices}
    count = {"old": 0, "new": 0, "same": 0}
    for pair in pairs:
        if pair["id"] in answers:
            choice = answers[pair["id"]]
            count[pair["models"][choice] if choice in (0, 1) else "same"] += 1
    return count
