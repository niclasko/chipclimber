import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from chipclimber import prefer
from chipclimber import tokenizer as tk
from chipclimber.listen import listen_server
from chipclimber.model import ChipClimber, ModelConfig
from chipclimber.taste import BAR, MEASURES, Taste, measure


def tune_of(pitch_at, bars=16) -> list[int]:
    """A lead over a slow bass, eight notes a bar."""
    notes = [tk.Note("p1", 4 * i, 4 * i + 4, pitch_at(i)) for i in range(8 * bars)]
    notes += [tk.Note("tr", BAR * b, BAR * b + 16, 40 + 5 * (b % 3)) for b in range(bars)]
    controls = {"key": "0_major", "tempo": "8", "energy": "medium", "length": "long"}
    controls = {name: "any" for name in tk.CONTROLS} | controls
    return tk.encode(tk.Song(notes, tk.tempo_step(8), controls))


THEME = [60, 62, 64, 65, 67, 65, 64, 62]


def test_measures_tell_loops_and_new_ideas_apart():
    rng = np.random.default_rng(0)
    named = {
        "loop": tune_of(lambda i: THEME[i % 8]),
        "stuck": tune_of(lambda i: 60),
        "random": tune_of(lambda i: int(rng.integers(50, 80))),
    }
    values = {k: dict(zip(MEASURES, measure(song))) for k, song in named.items()}
    assert values["loop"]["static"] == 1 and values["random"]["static"] == 0
    assert values["loop"]["theme"] == 1 and values["random"]["theme"] < 0.3
    assert values["random"]["new_ideas"] == 1 and values["loop"]["new_ideas"] == 0
    assert values["stuck"]["stuck"] == 1 and values["loop"]["stuck"] == 0
    assert values["loop"]["line"] < values["random"]["line"]
    assert values["loop"]["motif"] == 1 and values["random"]["motif"] < 0.1
    assert measure(tune_of(lambda i: 60, bars=3)) is None


def test_points_are_lost_on_both_sides_and_choices_move_the_right_weight():
    size = len(MEASURES)
    taste = Taste(np.full(size, 0.4), np.full(size, 0.6))
    middle, low, high = (np.full(size, x) for x in (0.5, 0.1, 0.9))
    assert taste.score(middle) == 1
    assert taste.score(low) == pytest.approx(taste.score(high)) and taste.score(low) < 1
    worse = middle.copy()
    worse[2] = 0.0
    taste.learn([(middle, worse)] * 10)
    assert taste.weights.argmax() == 2


def test_unfinished_pool_file_is_ignored(tmp_path):
    folder = tmp_path / "pool"
    folder.mkdir()
    (folder / "00000.json").write_text(json.dumps([{"request": 0}]), encoding="utf-8")
    (folder / "00005.part").write_text('[{"request": 5', encoding="utf-8")
    assert prefer.read_pool(tmp_path) == [{"request": 0}]


def test_preference_step_raises_the_better_song_and_ignores_padding():
    torch.manual_seed(0)
    config = ModelConfig(vocab=len(tk.VOCAB), context=400, dim=32, layers=2, heads=2, hidden=48)
    model, device = ChipClimber(config).eval(), torch.device("cpu")
    frozen = ChipClimber(config).eval()
    frozen.load_state_dict(model.state_dict())
    better, worse = tune_of(lambda i: THEME[i % 8], 8), tune_of(lambda i: 60, 4)
    pairs = [({"key": "0_major", "tempo": "8", "length": "long"}, better, worse)]
    hide = np.array([False])
    assert prefer.margins(model, frozen, pairs, hide, device).item() == pytest.approx(0, abs=1e-2)
    _, mask = prefer._rows(pairs, hide, device)
    alone = [t for t in worse[tk.PREFIX_LENGTH :] if t != tk.ID["EOS"]]
    assert mask.sum(1).tolist()[1] == len(alone)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    (-prefer.margins(model, frozen, pairs, hide, device).sum()).backward()
    optimizer.step()
    assert prefer.margins(model, frozen, pairs, hide, device).item() > 0


def test_listening_page_is_blind_and_saves_only_valid_choices(tmp_path):
    song = tune_of(lambda i: THEME[i % 8])
    pairs = [{"id": 0, "controls": {}, "songs": [song, song], "models": ["old", "new"]}]
    choices = tmp_path / "choices.jsonl"
    server = listen_server(pairs, choices, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(row, kind="application/json"):
        request = urllib.request.Request(
            base + "/local/choice", json.dumps(row).encode(), {"Content-Type": kind}
        )
        try:
            return urllib.request.urlopen(request).status
        except urllib.error.HTTPError as error:
            return error.code

    try:
        text = urllib.request.urlopen(base + "/local/pairs").read().decode()
        assert "models" not in text and "old" not in text
        assert post({"id": 0, "choice": 1}) == 200
        assert post({"id": 9, "choice": 1}) == 400
        assert post({"id": 0, "choice": 1}, "text/plain") == 404
    finally:
        server.shutdown()
        server.server_close()
    assert prefer.read_lines(choices) == [{"id": 0, "choice": 1}]
    assert prefer.tally(pairs, prefer.read_lines(choices)) == {"old": 0, "new": 1, "same": 0}
