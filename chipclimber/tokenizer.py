"""Turn NES MIDI files into compact, beat-aligned tokens and back.

A song is a short control prefix followed by bars:

    BOS scene mode tempo energy length  BAR pos_0 [timbre] note dur [timbre] note dur pos_4 ...  EOS

Time is measured in units of 1/32 bar. Every voice (two pulses, triangle, noise) has its own pitch
tokens, and a timbre token is only written when that voice changes sound.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

TICKS_PER_FRAME = 735  # NES-MDB uses 44100 ticks per second, the NES runs at 60 frames per second
UNITS_PER_BAR = 32
VOICES = ("p1", "p2", "tr", "no")
PITCH_RANGE = {"p1": (33, 96), "p2": (33, 96), "tr": (21, 96), "no": (1, 16)}
DURATIONS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 48, 64)

# Frames per sixteenth note. The range spans one octave, so each song has a single valid tempo.
MIN_STEP, MAX_STEP, TEMPOS = 5.5, 11.0, 16

SCENES = (
    "any", "title", "stage", "boss", "overworld", "dungeon", "town",
    "space", "water", "ending", "victory", "gameover", "menu", "story",
)  # fmt: skip
MODES = ("major", "minor")
ENERGIES = ("calm", "medium", "busy", "frantic")
ENERGY_LIMITS = (6.0, 10.0, 15.0)  # notes per second
LENGTHS = ("jingle", "short", "long")
LENGTH_LIMITS = (10.0, 30.0)  # seconds

# First match wins, so specific scenes come before generic ones.
SCENE_PATTERNS = (
    ("gameover", r"game ?over|death|dead|dying|miss\b|lose|lost|defeat|continue|failed"),
    ("victory", r"clear|victory|\bwin\b|winner|fanfare|complete|congrat|bonus|level ?up|champion|goal"),
    ("ending", r"ending|credit|staff|epilogue|finale"),
    ("boss", r"boss|battle|fight|duel|versus|enemy|danger|showdown|combat|wily"),
    ("title", r"title|main ?theme|opening|theme ?song"),
    ("space", r"space|\bmoon|\bstars?\b|galaxy|planet|universe|cosmos|alien|orbit|\bsky\b|cloud|flying|airship"),
    ("water", r"water|sea\b|ocean|aqua|river|lake|swim|beach|sail|ship|island"),
    ("dungeon", r"dungeon|castle|cave|tower|palace|temple|fortress|crypt|tomb|labyrinth|maze|undergr|\bhell\b|ruins|lair"),
    ("town", r"town|village|shop|house|inn\b|church|city|store|home|bar\b|casino"),
    ("overworld", r"over ?world|field|map|forest|desert|mountain|travel|journey|adventure|plain|world"),
    ("menu", r"select|menu|password|name|option|entry|ranking|score|setup|mode|register|config"),
    ("story", r"intro|prologue|story|demo|cutscene|scene|briefing|dialog|message|memor|sad"),
    ("stage", r"stage|level|area|round|act\b|action|bgm|zone|mission|theme|race|game|play|chapter"),
)  # fmt: skip


def _vocabulary() -> list[str]:
    tokens = ["PAD", "BOS", "CONT", "EOS", "BAR"]
    tokens += [f"scene_{x}" for x in SCENES]
    tokens += [f"mode_{x}" for x in MODES]
    tokens += [f"tempo_{i}" for i in range(TEMPOS)]
    tokens += [f"energy_{x}" for x in ENERGIES]
    tokens += [f"length_{x}" for x in LENGTHS]
    tokens += [f"pos_{i}" for i in range(UNITS_PER_BAR)]
    tokens += [f"dur_{d}" for d in DURATIONS]
    tokens += [f"timbre_{v}_{d}_{e}" for v in range(4) for d in range(4) for e in range(3)]
    for voice in VOICES:
        low, high = PITCH_RANGE[voice]
        tokens += [f"{voice}_{p}" for p in range(low, high + 1)]
    return tokens


VOCAB = _vocabulary()
ID = {token: i for i, token in enumerate(VOCAB)}
PREFIX_LENGTH = 6


@dataclass
class Note:
    voice: str
    start: float  # frames when parsed, units once quantized
    end: float
    pitch: int
    volume: int = 2  # 0..3
    duty: int = 2  # 0..3, pulse width 12.5, 25, 50 and 75 percent
    envelope: int = 0  # 0 steady, 1 decay, 2 swell


@dataclass
class Song:
    notes: list[Note]
    step: float  # frames per sixteenth note
    controls: dict[str, str] = field(default_factory=dict)


def tempo_index(step: float) -> int:
    position = math.log(step / MIN_STEP) / math.log(MAX_STEP / MIN_STEP)
    return min(TEMPOS - 1, max(0, int(position * TEMPOS)))


def tempo_step(index: int) -> float:
    return MIN_STEP * (MAX_STEP / MIN_STEP) ** ((index + 0.5) / TEMPOS)


def split_title(name: str) -> tuple[str, str]:
    """'224_MegaMan_10_11DrWilyStage1' -> ('Mega Man', 'Dr Wily Stage 1')."""
    match = re.match(r"\d+_(.*?)_\d+_\d\d(.*)", name)
    game, title = match.groups() if match else ("", name)

    def spaced(text: str) -> str:
        text = re.sub(r"(?<=[a-z])(?=[A-Z0-9])|(?<=[0-9])(?=[A-Z])", " ", text)
        return re.sub(r"[_\s]+", " ", text).strip()

    return spaced(game), spaced(title)


def scene_of(title: str) -> str:
    text = title.lower()
    return next((scene for scene, pattern in SCENE_PATTERNS if re.search(pattern, text)), "any")


def read_midi(path: str | Path) -> list[Note]:
    import mido

    notes: list[Note] = []
    for track in mido.MidiFile(str(path)).tracks:
        if track.name not in VOICES:
            continue
        tick, duty, current, volumes = 0, 2, None, []
        for event in track:
            tick += event.time
            if volumes:
                volumes[-1][1] += event.time
            frame = tick / TICKS_PER_FRAME
            if event.type in ("note_on", "note_off", "end_of_track"):
                if current is not None and frame > current.start:
                    _finish(current, frame, volumes)
                    notes.append(current)
                current, volumes = None, []
                if event.type == "note_on" and event.velocity:
                    pulse_duty = duty if track.name in ("p1", "p2") else 0
                    current = Note(track.name, frame, frame, event.note, duty=pulse_duty)
                    volumes = [[event.velocity, 0]]
            elif event.type == "control_change" and event.control == 12:
                duty = event.value % 4
                if current is not None and frame - current.start < 1 and track.name != "no":
                    current.duty = duty
            elif event.type == "control_change" and event.control == 11 and current is not None:
                volumes.append([event.value, 0])
    return sorted(notes, key=lambda n: (n.start, VOICES.index(n.voice)))


def _finish(note: Note, end: float, volumes: list[list[int]]) -> None:
    """Set the end time and summarise the frame-by-frame volume curve."""
    note.end = end
    if note.voice == "tr":
        return
    tail = volumes[-max(1, len(volumes) // 3) :]
    level = sum(v * n for v, n in tail) / max(1, sum(n for _, n in tail))
    first, loudest = volumes[0][0], max(v for v, _ in volumes)
    note.volume = sum(loudest >= limit for limit in (4, 7, 11))
    note.envelope = 1 if level < 0.6 * loudest else 2 if level > 1.3 * first else 0


def _onset_clusters(notes: list[Note]) -> list[float]:
    clusters: list[float] = []
    for note in notes:
        if not clusters or note.start - clusters[-1] > 1.6:
            clusters.append(note.start)
    return clusters


def estimate_step(clusters: list[float]) -> tuple[float, float]:
    """Return (frames per sixteenth, confidence) by scoring how well onset gaps fit each grid."""
    import numpy as np

    times = np.asarray(clusters)
    if len(times) < 12:
        return 7.5, 0.0
    gaps = np.concatenate([times[k:] - times[:-k] for k in (1, 2, 3, 4)])
    gaps = gaps[(gaps >= 3) & (gaps <= 100)]
    if len(gaps) < 12:
        return 7.5, 0.0
    steps = np.arange(MIN_STEP, MAX_STEP, 0.02)
    error = np.abs(gaps[None] - np.round(gaps[None] / steps[:, None]) * steps[:, None])
    fit = np.exp(-((error / 0.8) ** 2)).mean(1)
    chance = 0.8 * math.sqrt(math.pi) / steps
    score = (fit - chance) / (1 - chance)
    best = int(score.argmax())
    return float(steps[best]), float(score[best])


def quantize(notes: list[Note], step: float) -> list[Note]:
    """Snap notes to units of half a sixteenth, re-anchoring at every onset so tempo cannot drift."""
    unit = step / 2
    grid: list[tuple[float, int]] = []
    for time in _onset_clusters(notes):
        if not grid:
            grid.append((time, 0))
            continue
        last_time, last_unit = grid[-1]
        position = last_unit + (time - last_time) / unit
        # Prefer landing on a sixteenth unless the onset clearly sits between two.
        even = 2 * round(position / 2)
        target = even if abs(position - even) * unit <= 1.3 else round(position)
        if target > last_unit:
            grid.append((time, target))

    result: dict[tuple[str, int], Note] = {}
    index = 0
    for note in notes:
        while index + 1 < len(grid) and grid[index + 1][0] <= note.start + 0.01:
            index += 1
        start = grid[index][1]
        length = max(1, round((note.end - note.start) / unit))
        key = (note.voice, start)
        if key not in result or length > result[key].end - start:
            result[key] = Note(
                note.voice, start, start + length, note.pitch, note.volume, note.duty, note.envelope
            )
    return sorted(result.values(), key=lambda n: (n.start, VOICES.index(n.voice)))


_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def mode_of(notes: list[Note]) -> str:
    """Major or minor, using the Krumhansl key profiles."""
    import numpy as np

    weights = np.zeros(12)
    for note in notes:
        if note.voice != "no":
            weights[note.pitch % 12] += min(8, note.end - note.start)
    if weights.std() == 0:
        return "major"
    fit = {
        mode: max(np.corrcoef(weights, np.roll(profile, key))[0, 1] for key in range(12))
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR))
    }
    return max(fit, key=fit.get)


def bucket(value: float, limits: tuple[float, ...], names: tuple[str, ...]) -> str:
    return names[sum(value >= limit for limit in limits)]


def load_song(path: str | Path, min_confidence: float = 0.35) -> Song | None:
    """Read one NES-MDB file. Returns None for sound effects and songs without a clear beat."""
    raw = read_midi(path)
    if len(raw) < 24:
        return None
    step, confidence = estimate_step(_onset_clusters(raw))
    notes = quantize(raw, step)
    melodic = sum(n.voice != "no" for n in notes)
    if confidence < min_confidence or melodic < 16 or max(n.end for n in notes) < UNITS_PER_BAR:
        return None
    seconds = max(n.end for n in notes) * step / 2 / 60
    controls = {
        "scene": scene_of(split_title(Path(path).stem)[1]),
        "mode": mode_of(notes),
        "tempo": str(tempo_index(step)),
        "energy": bucket(len(notes) / seconds, ENERGY_LIMITS, ENERGIES),
        "length": bucket(seconds, LENGTH_LIMITS, LENGTHS),
    }
    return Song(notes, step, controls)


def encode_controls(controls: dict[str, str], start: str = "BOS") -> list[int]:
    keys = ("scene", "mode", "tempo", "energy", "length")
    return [ID[start]] + [ID[f"{key}_{controls[key]}"] for key in keys]


def encode(song: Song) -> list[int]:
    tokens = encode_controls(song.controls)
    by_unit: dict[int, list[Note]] = defaultdict(list)
    for note in song.notes:
        by_unit[int(note.start)].append(note)
    timbre: dict[str, str] = {}
    bar = -1
    for unit in sorted(by_unit):
        while bar < unit // UNITS_PER_BAR:
            bar += 1
            tokens.append(ID["BAR"])
            timbre.clear()  # restate sounds each bar so any bar is a valid starting point
        tokens.append(ID[f"pos_{unit % UNITS_PER_BAR}"])
        for note in by_unit[unit]:
            low, high = PITCH_RANGE[note.voice]
            pitch = note.pitch
            while pitch > high:
                pitch -= 12
            while pitch < low:
                pitch += 12
            sound = f"timbre_{note.volume}_{note.duty}_{note.envelope}"
            if note.voice != "tr" and timbre.get(note.voice) != sound:
                timbre[note.voice] = sound
                tokens.append(ID[sound])
            length = min(DURATIONS, key=lambda d: abs(d - (note.end - note.start)))
            tokens += [ID[f"{note.voice}_{pitch}"], ID[f"dur_{length}"]]
    return tokens + [ID["EOS"]]


def decode(tokens: list[int]) -> Song:
    """Inverse of encode. Skips anything malformed, so it is safe on model output."""
    notes: list[Note] = []
    controls: dict[str, str] = {}
    bar, position, pending = -1, 0, None
    sound: tuple[int, ...] | None = None
    sounds: dict[str, tuple[int, ...]] = {}
    for token in tokens:
        kind, _, value = VOCAB[token].partition("_")
        if kind == "EOS":
            break
        if kind == "BAR":
            bar, position, pending, sound = bar + 1, 0, None, None
        elif kind in ("scene", "mode", "tempo", "energy", "length"):
            controls[kind] = value
        elif kind == "pos":
            position, pending, sound = int(value), None, None
        elif kind == "timbre":
            sound = tuple(int(x) for x in value.split("_"))
        elif kind in VOICES:
            if sound and kind != "tr":
                sounds[kind] = sound
            pending, sound = (kind, int(value)), None
        elif kind == "dur" and pending and bar >= 0:
            voice, pitch = pending
            start = bar * UNITS_PER_BAR + position
            default = (2, 0, 0) if voice in ("tr", "no") else (2, 2, 0)
            volume, duty, envelope = sounds.get(voice, default)
            notes.append(Note(voice, start, start + int(value), pitch, volume, duty, envelope))
            pending = None
    return Song(notes, tempo_step(int(controls.get("tempo", TEMPOS // 2))), controls)


def write_midi(song: Song, path: str | Path) -> None:
    """Write a standard MIDI file with one track per NES voice."""
    import mido

    ticks = 60  # per unit, so 480 per quarter note
    midi = mido.MidiFile(ticks_per_beat=ticks * 8)
    tempo = mido.MetaMessage("set_tempo", tempo=round(song.step * 4 / 60 * 1e6))
    midi.tracks.append(mido.MidiTrack([tempo]))
    for channel, voice in enumerate(VOICES):
        track = mido.MidiTrack([mido.MetaMessage("track_name", name=voice)])
        channel = 9 if voice == "no" else channel
        if voice != "no":
            program = 38 if voice == "tr" else 80
            track.append(mido.Message("program_change", channel=channel, program=program))
        own = [n for n in song.notes if n.voice == voice]
        events = []
        for i, note in enumerate(own):
            end = min(note.end, own[i + 1].start) if i + 1 < len(own) else note.end
            key = note.pitch
            if voice == "no":
                key = 42 if note.pitch > 10 else 38 if note.pitch > 5 else 36
            events += [(note.start, 1, key, 40 + 25 * note.volume), (end, 0, key, 0)]
        clock = 0
        for time, _, key, velocity in sorted(events):
            delta = round((time - clock) * ticks)
            track.append(
                mido.Message("note_on", channel=channel, note=key, velocity=velocity, time=delta)
            )
            clock = time
        midi.tracks.append(track)
    midi.save(str(path))
