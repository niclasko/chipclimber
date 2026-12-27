"""Fine-tune the model towards its own better songs, using scores and blind listening choices."""

from __future__ import annotations

import copy
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from . import tokenizer as tk
from .generate import GUIDED, MAX_BATCH, _phrases, generate
from .model import ChipClimber, load, pick_device, save
from .taste import MEASURES, Taste, measure
from .train import half_precision, held_out_rows, loss_of, validate

COPY_LENGTH = 7  # intervals, so phrases of 8 notes
MOST_COPIED = 0.02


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


def known_phrases(root: Path) -> set[tuple]:
    return set().union(*(_phrases(s, COPY_LENGTH) for s in data.load_split(root, "train")))


def copied_share(song: list[int], known: set[tuple]) -> float:
    phrases = _phrases(song, COPY_LENGTH)
    return len(phrases & known) / len(phrases) if phrases else 0.0


def write_json(path: Path, value) -> None:
    """All or nothing, so a sudden stop never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(value), encoding="utf-8")
    partial.replace(path)


def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)


def make_pool(root: Path, checkpoint: Path, out: Path, count: int, each: int, seed: int = 100):
    """Write `each` songs for each of `count` requests. Stop any time: it continues where it was."""
    folder = out / "pool"
    folder.mkdir(parents=True, exist_ok=True)
    done = len({row["request"] for row in read_pool(out)})
    wanted = requests(root, count, seed)
    model, known = load(checkpoint, pick_device()), known_phrases(root)
    group, start = max(1, MAX_BATCH // each), time.time()
    first = done
    while done < count:
        part = wanted[done : done + group]
        songs = generate(model, [c for c in part for _ in range(each)], seed=seed + done)
        rows = [
            {
                "request": done + i // each,
                "controls": part[i // each],
                "copied": round(copied_share(song, known), 4),
                "song": song,
            }
            for i, song in enumerate(songs)
        ]
        write_json(folder / f"{done:05d}.json", rows)
        done += len(part)
        pace = (time.time() - start) / (done - first)
        print(f"{done}/{count} requests, {pace * (count - done) / 60:.0f} min left", flush=True)


def read_pool(out: Path) -> list[dict]:
    files = sorted((out / "pool").glob("*.json"))
    return [row for file in files for row in json.loads(file.read_text(encoding="utf-8"))]


def by_request(rows: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        row["measures"] = measure(row["song"])
        if row["measures"] is not None:
            groups[row["request"]].append(row)
    return [group for group in groups.values() if len(group) > 1]


def listening_pairs(rows: list[dict], taste: Taste, count: int = 24, seed: int = 0) -> list[dict]:
    """Pairs for the same request: half clearly different according to the score, half drawn blindly."""
    rng = np.random.default_rng(seed)
    groups = by_request(rows)
    pairs = []
    for i, at in enumerate(rng.permutation(len(groups))[:count]):
        group = sorted(groups[at], key=lambda row: taste.score(row["measures"]))
        a, b = (0, -1) if i % 2 else rng.choice(len(group), 2, replace=False)
        pair = [group[a], group[b]]
        rng.shuffle(pair)
        pairs.append({"id": i, "controls": pair[0]["controls"], "songs": [r["song"] for r in pair]})
    return pairs


def heard(pairs: list[dict], choices: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """(preferred, other) measures for every pair with a clear favourite. The last answer counts."""
    answers = {row["id"]: row["choice"] for row in choices}
    found = []
    for pair in pairs:
        choice = answers.get(pair["id"])
        if choice in (0, 1):
            values = [measure(pair["songs"][choice]), measure(pair["songs"][1 - choice])]
            if all(v is not None for v in values):
                found.append(tuple(values))
    return found


def all_choices(out: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    if not (out / "pairs.json").exists():
        return []
    pairs = json.loads((out / "pairs.json").read_text(encoding="utf-8"))
    return heard(pairs, read_lines(out / "choices.jsonl"))


def training_pairs(rows: list[dict], taste: Taste, least_gap: float = 0.1) -> list[tuple]:
    """(controls, better, worse) for each request, at most four, skipping copies and close calls."""
    pairs = []
    for group in by_request(rows):
        for row in group:
            row["score"] = taste.score(row["measures"])
            row["obeys"] = obedience(row["controls"], row["song"])
        ranked = sorted(group, key=lambda row: -row["score"])
        good = [row for row in ranked if row["copied"] <= MOST_COPIED]
        for better, worse in itertools.product(good[:2], ranked[-2:]):
            # A nicer song that ignores the request would teach the model to stop listening.
            if (
                better["score"] - worse["score"] >= least_gap
                and better["obeys"] >= worse["obeys"] - 0.15
            ):
                pairs.append((better["controls"], better["song"], worse["song"]))
    return pairs


def obedience(controls: dict[str, str], song: list[int]) -> float:
    """Share of the measurable labels in the request that the song really has."""
    notes = tk.decode(song).notes
    key = tk.key_of(notes)
    found = {"key": key, **tk.traits_of(notes, key)}
    return float(np.mean([found[k] == v for k, v in controls.items() if k in found]))


def _rows(pairs: list[tuple], hide: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Better songs first, then the worse ones, padded, with a mask over the tokens that count."""
    songs = []
    for which in (1, 2):
        for pair, hidden in zip(pairs, hide):
            controls = {k: v for k, v in pair[0].items() if not (hidden and k in GUIDED)}
            body = [t for t in pair[which][tk.PREFIX_LENGTH :] if t != tk.ID["EOS"]]
            songs.append(tk.encode_controls(controls) + body)
    longest = max(map(len, songs))
    rows = torch.tensor([s + [tk.ID["PAD"]] * (longest - len(s)) for s in songs], device=device)
    mask = rows[:, 1:] != tk.ID["PAD"]
    mask[:, : tk.PREFIX_LENGTH - 1] = False
    return rows, mask


def log_likelihood(model: ChipClimber, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    on_gpu = rows.device.type == "cuda"
    with torch.autocast(rows.device.type, half_precision() if on_gpu else None, enabled=on_gpu):
        logits = model(rows[:, :-1])
    losses = F.cross_entropy(logits.float().transpose(1, 2), rows[:, 1:], reduction="none")
    return -(losses * mask).sum(1)


def margins(model, frozen, pairs, hide, device) -> torch.Tensor:
    """How much more the model now favours the better song than it did before fine-tuning."""
    rows, mask = _rows(pairs, hide, device)
    with torch.no_grad():
        before = log_likelihood(frozen, rows, mask)
    better, worse = (log_likelihood(model, rows, mask) - before).chunk(2)
    return better - worse


def tune(
    root: Path,
    checkpoint: Path,
    target: Path,
    pairs: list[tuple],
    steps: int = 600,
    batch: int = 4,
    lr: float = 1e-5,
    beta: float = 0.1,
    most_drift: float = 0.03,
    every: int = 50,
    seed: int = 0,
) -> Path | None:
    """Direct preference optimization, kept close to real music by ordinary training on real songs.

    Stops when the loss on unseen games has risen by `most_drift`, and keeps the best step before.
    Progress is saved at every check, and an interrupted run continues from the last one.
    """
    device = pick_device()
    status_file, snapshot = target.with_name("tune.json"), target.with_name("resume.pt")
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    unfinished = snapshot.exists() and not status.get("finished", True)
    model = load(checkpoint, device)
    frozen = copy.deepcopy(model).requires_grad_(False)
    pairs = [pairs[i] for i in np.random.default_rng(seed).permutation(len(pairs))]
    held = max(1, min(64, len(pairs) // 10))
    kept, pairs = pairs[:held], pairs[held:]
    context = model.config.context
    valid = held_out_rows(root, "valid", context, device)
    base = validate(model, valid)
    model.eval()  # dropout would blur the comparison with the frozen copy
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    print(f"{len(pairs)} pairs to learn from, {held} kept aside, starting loss {base:.4f}")

    log, best, done, saved = [], -np.inf, 0, False
    if unfinished:
        state = torch.load(snapshot, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        log, best, done, saved = status["log"], state["best"], state["step"], state["saved"]
        log = [row for row in log if row["step"] <= done]
        print(f"Continuing after step {done}", flush=True)
    status = {"steps": steps, "pairs": len(pairs), "log": log, "finished": False, "saved": saved}
    write_json(status_file, status)
    rng = np.random.default_rng([seed, done])
    real = data.Batches(data.load_split(root, "train"), context, batch, [seed, done])
    for step in range(done + 1, steps + 1):
        chosen = [pairs[i] for i in rng.integers(len(pairs), size=batch)]
        # Generation compares predictions with and without labels, so both must improve.
        gain = margins(model, frozen, chosen, rng.random(batch) < 0.4, device)
        loss = -F.logsigmoid(beta * gain).mean()
        (loss + loss_of(model, torch.from_numpy(next(real)).to(device))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1, step / 20)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % every and step != steps:
            continue
        with torch.no_grad():
            test = [
                margins(model, frozen, kept[i : i + batch], np.zeros(batch), device)
                for i in range(0, held, batch)
            ]
        gains = torch.cat(test)
        score = F.logsigmoid(beta * gains).mean().item()
        drift = validate(model, valid) - base
        model.eval()
        agrees = (gains > 0).float().mean().item()
        log.append({"step": step, "agrees": agrees, "drift": drift, "time": time.time()})
        fine = drift <= most_drift
        if fine and score > best:
            best, saved = score, True
            save(model, target, step=step, valid=base + drift)
        print(
            f"step {step:4d}  prefers the better song {log[-1]['agrees']:.0%}  "
            f"loss on unseen games {drift:+.4f}{'  *' if saved and score == best else ''}",
            flush=True,
        )
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
        state |= {"best": best, "step": step, "saved": saved}
        torch.save(state, snapshot.with_suffix(".tmp"))
        snapshot.with_suffix(".tmp").replace(snapshot)
        status["saved"] = saved
        write_json(status_file, status)
        if not fine:
            print("Stopped: drifting too far from real music")
            break
    write_json(status_file, status | {"finished": True})
    snapshot.unlink(missing_ok=True)
    return target if saved else None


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
    known, report, written = known_phrases(root), {}, {}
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
    (out / "compare_choices.jsonl").unlink(missing_ok=True)
    write_json(out / "compare.json", pairs)
    write_json(out / "report.json", report)
    return report


def tally(pairs: list[dict], choices: list[dict]) -> dict[str, int]:
    answers = {row["id"]: row["choice"] for row in choices}
    count = {"old": 0, "new": 0, "same": 0}
    for pair in pairs:
        if pair["id"] in answers:
            choice = answers[pair["id"]]
            count[pair["models"][choice] if choice in (0, 1) else "same"] += 1
    return count
