import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from chipclimber import data, hits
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


def test_tuning_learns_the_hits_and_clears_older_results(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = ModelConfig(vocab=len(tk.VOCAB), context=300, dim=32, layers=1, heads=2, hidden=48)
    save(ChipClimber(config), tmp_path / "old.pt")
    songs = [np.array(tune_of(lambda i, k=k: THEME[(i + k) % 8], 8)) for k in range(4)]
    monkeypatch.setattr(data, "load_split", lambda root, split: songs)
    monkeypatch.setattr(hits, "hit_songs", lambda root: songs[:1])
    monkeypatch.setattr(hits, "pick_device", lambda: torch.device("cpu"))
    before = (tmp_path / "old.pt").read_bytes()
    (tmp_path / "report.json").write_text("{}", encoding="utf-8")
    target = hits.tune(tmp_path, tmp_path / "old.pt", tmp_path, 6, batch=2, lr=1e-2, every=3)
    status = json.loads((tmp_path / "hits.json").read_text(encoding="utf-8"))
    assert target.exists() and (tmp_path / "old.pt").read_bytes() == before
    assert not (tmp_path / "report.json").exists()
    assert [row["step"] for row in status["log"]] == [0, 3, 6] and status["finished"]
    assert status["log"][-1]["hits"] < status["log"][0]["hits"]


def test_hits_are_found_whatever_the_punctuation_and_never_in_unseen_games(tmp_path, monkeypatch):
    listed = tmp_path / "hits.txt"
    listed.write_text("# note\nDr. Mario | Fever (Fast); Chill\n", encoding="utf-8")
    for split, name in (
        ("train", "082_DrMario_02_03FeverFast"),
        ("valid", "082_DrMario_03_04Chill"),
    ):
        (tmp_path / split).mkdir()
        (tmp_path / split / f"{name}.mid").touch()
    monkeypatch.setattr(hits, "HITS", listed)
    monkeypatch.setattr(data, "download", lambda root: root)
    song = tk.decode(tune_of(lambda i: THEME[i % 8]))
    monkeypatch.setattr(tk, "load_song", lambda path: song)
    assert len(hits.hit_songs(tmp_path)) == 1
    monkeypatch.setattr(hits, "original", lambda root, name: name)
    assert hits.play_hit(tmp_path, "Dr. Mario", "Fever (Fast)") == "082_DrMario_02_03FeverFast"
    assert hits.play_hit(tmp_path, "Dr. Mario", "Chill") is None  # listed, but in an unseen game
    assert hits.play_hit(tmp_path, "Dr. Mario", "Not listed") is None


def test_studio_is_blind_and_accepts_only_valid_local_requests(tmp_path):
    song = tune_of(lambda i: THEME[i % 8])
    pairs = [{"id": 0, "controls": {}, "songs": [song, song], "models": ["old", "new"]}]
    hits.write_json(tmp_path / "compare.json", pairs)
    hits.write_json(tmp_path / "report.json", {"old": {}, "new": {}})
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

    choice = {"id": 0, "choice": 1}
    try:
        assert "models" not in ask("pairs")[1] and '"old"' not in ask("pairs")[1]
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
