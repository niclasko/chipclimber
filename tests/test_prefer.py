import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from chipclimber import data, prefer
from chipclimber import tokenizer as tk
from chipclimber.model import ChipClimber, ModelConfig, save
from chipclimber.studio import Studio, serve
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


def test_returning_melody_beats_both_wandering_and_looping():
    rng = np.random.default_rng(0)
    phrases = rng.integers(55, 75, (4, 32)).tolist()

    def pick(order):
        return tune_of(lambda i: phrases[order[i // 32]][i % 32])

    taste = Taste.from_songs([pick(o) for o in ([0, 1, 0, 1], [0, 0, 1, 0], [0, 1, 2, 0])] * 3)
    theme = taste.score(measure(pick([0, 1, 1, 0])))
    assert theme > taste.score(measure(tune_of(lambda i: int(rng.integers(55, 75)))))
    assert theme > taste.score(measure(tune_of(lambda i: THEME[i % 8])))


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


def test_interrupted_tuning_continues(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = ModelConfig(vocab=len(tk.VOCAB), context=300, dim=32, layers=1, heads=2, hidden=48)
    save(ChipClimber(config), tmp_path / "old.pt")
    songs = [np.array(tune_of(lambda i, k=k: THEME[(i + k) % 8], 8)) for k in range(4)]
    monkeypatch.setattr(data, "load_split", lambda root, split: songs)
    monkeypatch.setattr(prefer, "pick_device", lambda: torch.device("cpu"))
    better, worse = tune_of(lambda i: THEME[i % 8], 6), tune_of(lambda i: 60, 6)
    pairs = [({"key": "0_major", "tempo": "8", "length": "long"}, better, worse)] * 12
    target = tmp_path / "best.pt"

    def run(steps):
        return prefer.tune(
            tmp_path, tmp_path / "old.pt", target, pairs, steps, batch=2, lr=1e-3, every=2
        )

    write, calls = prefer.write_json, []

    def power_cut(path, value):
        write(path, value)
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(prefer, "write_json", power_cut)
    with pytest.raises(KeyboardInterrupt):
        run(6)
    monkeypatch.setattr(prefer, "write_json", write)
    assert run(6) == target
    status = json.loads((tmp_path / "tune.json").read_text(encoding="utf-8"))
    assert [row["step"] for row in status["log"]] == [2, 4, 6] and status["finished"]
    assert not (tmp_path / "resume.pt").exists()


def test_studio_is_blind_and_accepts_only_valid_local_requests(tmp_path):
    song = tune_of(lambda i: THEME[i % 8])
    pairs = [{"id": 0, "controls": {}, "songs": [song, song], "models": ["old", "new"]}]
    prefer.write_json(tmp_path / "compare.json", pairs)
    prefer.write_json(tmp_path / "report.json", {"old": {}, "new": {}})
    server = serve(Studio(tmp_path, tmp_path / "none.pt", tmp_path), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/local"

    def ask(path, row=None, **headers):
        body = None if row is None else json.dumps(row).encode()
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        request = urllib.request.Request(
            f"{base}/{path}", body, {"Content-Type": "application/json", **headers}
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, ""

    choice = {"set": "final", "id": 0, "choice": 1}
    try:
        assert "models" not in ask("pairs/final")[1] and '"old"' not in ask("pairs/final")[1]
        assert "tally" not in json.loads(ask("state")[1])["final"]
        assert ask("choice", choice | {"id": 9})[0] == 400
        assert ask("choice", choice | {"choice": True})[0] == 400
        assert ask("choice", choice, Content_Type="text/plain")[0] == 403
        assert ask("state", Host="evil.example:80")[0] == 403
        assert ask("start", {"job": "serve"})[0] == 400
        status, answer = ask("choice", choice)
        assert status == 200
        assert json.loads(answer)["final"]["tally"] == {"old": 0, "new": 1, "same": 0}
    finally:
        server.shutdown()
        server.server_close()
