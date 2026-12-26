import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chipclimber import data
from chipclimber import tokenizer as tk
from chipclimber.generate import Grammar, generate
from chipclimber.model import ChipClimber, ModelConfig

CONTROLS = {
    "scene": "boss",
    "key": "9_minor",
    "tempo": "5",
    "energy": "busy",
    "length": "long",
    "register": "low",
    "drums": "some",
    "touch": "short",
    "color": "plain",
    "motion": "jumpy",
}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = ModelConfig(vocab=len(tk.VOCAB), context=256, dim=32, layers=2, heads=2, hidden=48)
    return ChipClimber(config).eval()


def demo_song() -> tk.Song:
    notes = [
        tk.Note("p1", 0, 4, 60, 3, 1, 1),
        tk.Note("tr", 0, 8, 40, 2, 0, 0),
        tk.Note("no", 0, 1, 13, 1, 0, 1),
        tk.Note("p2", 6, 8, 67, 1, 3, 2),
        tk.Note("p1", 70, 86, 62, 3, 1, 1),
    ]
    return tk.Song(notes, tk.tempo_step(5), dict(CONTROLS))


def test_future_tokens_cannot_change_earlier_predictions(model):
    a = torch.randint(5, len(tk.VOCAB), (1, 40))
    b = a.clone()
    b[0, 25:] = torch.randint(5, len(tk.VOCAB), (15,))
    torch.testing.assert_close(model(a)[:, :25], model(b)[:, :25])


def test_cached_decoding_matches_full_forward(model):
    tokens = torch.randint(5, len(tk.VOCAB), (2, 30))
    cache = model.new_cache()
    steps = [model(tokens[:, :6], cache)]
    steps += [model(tokens[:, i : i + 1], cache) for i in range(6, 30)]
    torch.testing.assert_close(torch.cat(steps, 1), model(tokens), atol=1e-4, rtol=1e-3)


def test_tokens_round_trip_across_an_empty_bar():
    song = demo_song()
    decoded = tk.decode(tk.encode(song))
    assert decoded.notes == song.notes
    assert decoded.controls == song.controls


@pytest.mark.parametrize("step", [6.0, 7.5, 10.0])
def test_beat_grid_is_recovered_despite_jitter(step):
    rng = np.random.default_rng(0)
    units = np.cumsum(rng.choice([2, 4, 6, 8], 200))
    starts = units * step / 2 + rng.integers(0, 2, 200) * 0.5
    notes = [tk.Note("p1", s, s + 2, 60) for s in starts]
    estimate, confidence = tk.estimate_step(tk._onset_clusters(notes))
    assert estimate == pytest.approx(step, abs=0.1) and confidence > 0.5
    assert [n.start for n in tk.quantize(notes, estimate)] == list(units - units[0])


@pytest.mark.parametrize(
    "name, scene",
    [
        ("235_Metroid_02_03Brinstar", "any"),
        ("224_MegaMan_10_11DrWilyStage1", "boss"),
        ("058_Contra_03_04TriumphantReturn1StageClear", "victory"),
        ("351_ThePandaPrince_04_05AquaticAmbienceLevel2", "water"),
    ],
)
def test_scene_comes_from_whole_words_in_the_title(name, scene):
    assert tk.scene_of(tk.split_title(name)[1]) == scene


def test_transposition_moves_all_melodic_voices_together():
    tokens = np.array(tk.encode(demo_song()), dtype=np.int16)
    batches = data.Batches([tokens], context=64, batch=1)
    original = tk.decode(list(tokens)).notes
    shifts = set()
    for _ in range(20):
        moved = tk.decode(list(batches._augment(tokens))).notes
        deltas = {b.pitch - a.pitch for a, b in zip(original, moved) if a.voice != "no"}
        assert len(deltas) == 1
        assert [n.pitch for n in moved if n.voice == "no"] == [13]
        shifts |= deltas
    assert len(shifts) > 3


def test_key_label_follows_the_transposition():
    tokens = np.array(tk.encode(demo_song()), dtype=np.int16)
    batches = data.Batches([tokens], context=64, batch=1)
    seen = set()
    for _ in range(40):
        moved = tk.decode(list(batches._augment(tokens)))
        if moved.controls["key"] == "any":
            continue
        shift = moved.notes[0].pitch - 60
        assert moved.controls["key"] == f"{(9 + shift) % 12}_minor"
        seen.add(shift)
    assert len(seen) > 3


def test_key_and_traits_of_a_simple_tune():
    scale = [69, 71, 72, 74, 76, 77, 80, 81, 76, 72, 69, 69]  # A harmonic minor
    notes = [tk.Note("p1", 4 * i, 4 * i + 4, pitch) for i, pitch in enumerate(scale)]
    key = tk.key_of(notes)
    assert key == "9_minor"
    traits = tk.traits_of(notes, key)
    assert traits == {
        "register": "high",
        "drums": "none",
        "touch": "long",
        "color": "plain",
        "motion": "smooth",
    }


def test_published_collection_holds_no_music():
    path = Path(__file__).parent.parent / "docs" / "collection.json"
    collection = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for tracks in collection["games"].values() for row in tracks]
    assert len(rows) > 4000
    assert all(len(row) == 3 + len(collection["fields"]) for row in rows)
    assert all(isinstance(cell, (str, int)) for row in rows for cell in row)


def test_untrained_model_still_writes_valid_songs(model):
    songs = generate(model, [CONTROLS] * 3, bars=2, temperature=1.5, top_p=1.0, seed=1)
    for song in songs:
        grammar = Grammar(2)
        for token in song[tk.PREFIX_LENGTH :]:
            assert grammar.allowed()[token], tk.VOCAB[token]
            grammar.push(token)
        notes = [t for t in song if tk.VOCAB[t].split("_")[0] in tk.VOICES]
        assert abs(len(tk.decode(song).notes) - len(notes)) <= 1  # the last one may be cut off
