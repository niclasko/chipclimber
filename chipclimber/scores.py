"""Turn public domain scores from PDMX into four NES voices, to pre-train on before the NES songs.

Expects PDMX.csv and the unpacked mid/ folder from https://zenodo.org/records/14984509 in one place.
Writes tokens.npz there, so `chipclimber train --data <folder>` works on it like on the NES songs.
"""

from __future__ import annotations

import csv
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import tokenizer as tk
from .data import MAX_SONG_TOKENS

GENRES = {"classical", "folk", "religiousmusic", "jazz"}
# Uploaders choose the licence themselves, so leave out what is unlikely to be theirs to give away.
DOUBTFUL = re.compile(
    r"game|nintendo|undertale|deltarune|zelda|mario|pok[eé]mon|sega|sonic|touhou|minecraft|final fantasy"
    r"|disney|pixar|anime|ghibli|soundtrack|movie|film|star wars|harry potter|\btv\b|\bost\b"
    r"|\bpop\b|\brock\b|metal|hip ?hop|cover|vocaloid|miku|beatles|abba|queen\b",
    re.IGNORECASE,
)


# Some old songs carry titles that nobody needs to read today. They are only kept off the web page.
UNKIND = re.compile(
    r"nigg|darke?y|darkie|coon\b|coons\b|negro|piccanin|pickanin|squaw|gyps|sambo|chink|fuck|shit|cunt|bitch",
    re.IGNORECASE,
)
TRADITIONAL = re.compile(r"^(na|misc|trad|anon|unknown|various|folk)\b", re.IGNORECASE)


def choose(folder: Path) -> dict[Path, dict[str, str]]:
    """The scores to use, each with its row from the index."""
    csv.field_size_limit(10**9)
    chosen = {}
    with (folder / "PDMX.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            wanted = all(
                row[f"subset:{name}"] == "True"
                for name in ("no_license_conflict", "all_valid", "deduplicated")
            )
            about = " ".join(
                row[name]
                for name in (
                    "tags",
                    "genres",
                    "groups",
                    "title",
                    "subtitle",
                    "song_name",
                    "artist_name",
                )
            )
            if (
                wanted
                and GENRES & set(row["genres"].split("-"))
                and 16 <= float(row["song_length.bars"] or 0) <= 200
                and not DOUBTFUL.search(about)
            ):
                chosen[folder / row["mid"]] = row
    return chosen


def read_score(
    path: Path,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]], float] | None:
    """Pitched notes and drum hits as (start, end, pitch) in units, plus frames per sixteenth."""
    import mido

    midi = mido.MidiFile(str(path))
    beat = midi.ticks_per_beat
    pitched, drums, tempos, meters = [], [], [], []
    for track in midi.tracks:
        tick, open_notes = 0, {}
        for event in track:
            tick += event.time
            if event.type == "set_tempo":
                tempos.append((tick, event.tempo))
            elif event.type == "time_signature":
                meters.append((tick, event.numerator * 4 / event.denominator))
            elif event.type in ("note_on", "note_off"):
                key = (event.channel, event.note)
                if key in open_notes:
                    start = open_notes.pop(key)
                    if tick > start:
                        (drums if event.channel == 9 else pitched).append((start, tick, event.note))
                if event.type == "note_on" and event.velocity:
                    open_notes[key] = tick
    if not pitched or not meters:
        return None
    meters.sort()
    # A first bar of odd length is an upbeat. After it, bars must have two or four beats throughout.
    upbeat = (
        len(meters) > 1 and meters[1][0] < meters[0][1] * beat * 1.01 and meters[0][1] not in (2, 4)
    )
    offset = meters[1][0] if upbeat else 0
    if any(beats not in (2, 4) for _, beats in meters[1 if upbeat else 0 :]):
        return None
    last = max(end for _, end, _ in pitched)
    tempos = sorted(tempos) or [(0, 500000)]
    spans = zip(tempos, [*tempos[1:], (last, 0)], strict=True)
    lengths = {}
    for (start, tempo), (end, _) in spans:
        lengths[tempo] = lengths.get(tempo, 0) + end - start
    step = max(lengths, key=lengths.get) / 1e6 * 60 / 4
    units = 8.0
    while step >= tk.MAX_STEP:
        step, units = step / 2, units * 2
    while step < tk.MIN_STEP:
        step, units = step * 2, units / 2

    lead = -offset / beat * units
    shift = lead + tk.UNITS_PER_BAR * -(lead // tk.UNITS_PER_BAR)
    exact = [s / beat * units + shift for s, _, _ in pitched]
    if np.mean([abs(x - round(x)) < 0.1 for x in exact]) < 0.9:
        return None  # mostly triplets or free timing, which the grid cannot hold

    def snap(notes):
        found = set()
        for start, end, pitch in notes:
            at = round(start / beat * units + shift)
            found.add((at, max(at + 1, round(end / beat * units + shift)), pitch))
        return sorted(found)

    return snap(pitched), snap(drums), step


def arrange(pitched, drums, seed: int = 0) -> list[tk.Note]:
    """The highest line becomes the melody, the lowest the bass, the next highest the second pulse."""
    rng = np.random.default_rng(seed)
    duties = {"p1": int(rng.integers(0, 3)), "p2": int(rng.integers(0, 3)), "tr": 0}
    envelopes = {"p1": int(rng.integers(0, 2)), "p2": int(rng.integers(0, 2)), "tr": 0}
    volumes = {"p1": 3, "p2": 2, "tr": 2}
    voices: dict[str, list[tk.Note]] = {"p1": [], "p2": [], "tr": []}
    chords: dict[int, dict[int, int]] = {}
    for start, end, pitch in pitched:
        chord = chords.setdefault(start, {})
        chord[pitch] = max(end, chord.get(pitch, 0))
    pitches = [pitch for _, _, pitch in pitched]
    last = {"p1": np.quantile(pitches, 0.85), "tr": np.quantile(pitches, 0.15)}

    def held(voice: str, at: int) -> tk.Note | None:
        own = voices[voice]
        return own[-1] if own and own[-1].end > at else None

    for at, chord in sorted(chords.items()):
        order = sorted(chord, reverse=True)
        parts = {}
        melody, bass = held("p1", at), held("tr", at)
        # A new top note only takes over the melody if nothing higher is still sounding there.
        if abs(order[0] - last["p1"]) <= abs(order[0] - last["tr"]) and not (
            melody and melody.pitch > order[0]
        ):
            parts["p1"] = order.pop(0)
        if (
            order
            and abs(order[-1] - last["tr"]) < abs(order[-1] - last["p1"])
            and not (bass and bass.pitch < order[-1])
        ):
            parts["tr"] = order.pop()
        if order:
            parts["p2"] = order[0]
        for voice, pitch in parts.items():
            own = voices[voice]
            if own and own[-1].end > at:
                own[-1].end = at
            own.append(
                tk.Note(
                    voice, at, chord[pitch], pitch, volumes[voice], duties[voice], envelopes[voice]
                )
            )
            if voice in last:
                last[voice] = 0.7 * last[voice] + 0.3 * pitch
    notes = [note for own in voices.values() for note in own]
    hits = {}
    for start, end, key in drums:
        rank = 0 if key in (35, 36) else 1 if key in (37, 38, 39, 40) else 2
        if start not in hits or rank < hits[start][0]:
            hits[start] = (rank, end)
    for start, (rank, end) in hits.items():
        notes.append(tk.Note("no", start, min(end, start + 2), (4, 8, 14)[rank], 2, 0, 1))
    return sorted(notes, key=lambda n: (n.start, tk.VOICES.index(n.voice)))


def load_score(path: Path) -> tk.Song | None:
    try:
        score = read_score(path)
    except (OSError, ValueError, EOFError, KeyError, IndexError):
        return None
    if not score:
        return None
    pitched, drums, step = score
    notes = arrange(pitched, drums, seed=len(pitched))
    first = min(n.start for n in notes) // tk.UNITS_PER_BAR * tk.UNITS_PER_BAR
    for note in notes:
        note.start -= first
        note.end -= first
    counts = [sum(n.voice == voice for n in notes) for voice in ("p1", "p2", "tr")]
    end = max(n.end for n in notes)
    seconds = end * step / 2 / 60
    density = len(notes) / seconds
    if min(counts) < 0.08 * sum(counts) or sum(counts) < 100 or not 3 <= density <= 22:
        return None
    key = tk.key_of(notes)
    controls = {
        "scene": "any",
        "key": key,
        "tempo": str(tk.tempo_index(step)),
        "energy": tk.bucket(density, tk.ENERGY_LIMITS, tk.ENERGIES),
        "length": tk.bucket(seconds, tk.LENGTH_LIMITS, tk.LENGTHS),
        **tk.traits_of(notes, key),
    }
    return tk.Song(notes, step, controls)


def _tokenize(path: Path) -> list[int] | None:
    song = load_score(path)
    return tk.encode(song)[:MAX_SONG_TOKENS] if song else None


def _readable(text: str) -> str:
    """Repair text that was decoded with the wrong alphabet, or return nothing if that fails."""
    if re.search(r"[ÃÂÐÑ]", text):
        try:
            text = text.encode("cp1252").decode("utf-8")
        except UnicodeError:
            return ""
    text = " ".join(text.split()).lstrip("? ")
    return "" if text == "NA" or UNKIND.search(text) or "http" in text else text[:80]


def _name(row: dict[str, str]) -> tuple[str, str] | None:
    """Composer and title, or nothing if they cannot be shown."""
    if UNKIND.search(f"{row['title']} {row['song_name']} {row['subtitle']}"):
        return None
    title = _readable(row["song_name"]) or _readable(row["title"])
    composer = _readable(row["artist_name"])
    return (
        ("Traditional" if not composer or TRADITIONAL.match(composer) else composer, title)
        if title
        else None
    )


def write_collection(folder: Path, target: Path) -> tuple[int, int]:
    """Composers, titles and measured traits for the web page, in the same form as the NES songs."""
    from .collection import FIELDS, HELD_OUT, TRAINED
    from .data import load_split

    names = json.loads((folder / "names.json").read_text(encoding="utf-8"))
    composers: dict[str, list] = {}
    index = 0
    for split, status in (("valid", HELD_OUT), ("train", TRAINED)):
        for tokens in load_split(folder, split):
            labels = dict(tk.VOCAB[t].split("_", 1) for t in tokens[1 : tk.PREFIX_LENGTH])
            labels["mode"] = labels["key"].split("_")[1]
            if names[index]:
                composer, title = names[index]
                composers.setdefault(composer, []).append(
                    [index, title, status, *(labels[f] for f in FIELDS)]
                )
            index += 1
    for pieces in composers.values():
        pieces.sort(key=lambda piece: piece[1].lower())
    ordered = dict(sorted(composers.items(), key=lambda item: (-len(item[1]), item[0].lower())))
    data = {"fields": FIELDS, "games": ordered}
    target.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return len(composers), sum(map(len, composers.values()))


def arranged(folder: Path, index: int) -> list[list[float]] | None:
    """One score as the model studied it, with times in frames, for listening on this computer."""
    from .data import load_split

    songs = load_split(folder, "valid") + load_split(folder, "train")
    if not 0 <= index < len(songs):
        return None
    song = tk.decode(songs[index].tolist())
    frames = song.step / 2
    return [
        [
            tk.VOICES.index(n.voice),
            n.start * frames,
            (n.end - n.start) * frames,
            n.pitch,
            n.volume,
            n.duty,
            n.envelope,
        ]
        for n in song.notes
    ]


def prepare(folder: Path, held_out: int = 200) -> int:
    chosen = choose(folder)
    paths = list(chosen)
    print(f"{len(paths)} scores chosen", flush=True)
    songs, seen = [], set()
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        for path, tokens in zip(paths, pool.map(_tokenize, paths, chunksize=32), strict=True):
            body = tuple(tokens[tk.PREFIX_LENGTH : 200]) if tokens else ()
            if body and body not in seen:
                seen.add(body)
                songs.append((np.array(tokens, dtype=np.int16), _name(chosen[path])))
    np.random.default_rng(0).shuffle(songs)
    names = [name for _, name in songs]
    songs = [tokens for tokens, _ in songs]
    arrays = {}
    for split, part in (("valid", songs[:held_out]), ("train", songs[held_out:])):
        arrays[f"{split}_tokens"] = np.concatenate(part)
        arrays[f"{split}_lengths"] = np.array([len(s) for s in part], dtype=np.int32)
        print(f"{split}: {len(part)} scores, {len(arrays[f'{split}_tokens']):,} tokens", flush=True)
    np.savez_compressed(folder / "tokens.npz", **arrays)
    (folder / "names.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return len(songs)
