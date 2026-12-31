"""The points in rehearse.py should not be easy to cheat."""

import numpy as np
import torch
from test_plan import song

from chipclimber import plan, rehearse
from chipclimber import tokenizer as tk
from chipclimber.model import ChipClimber, ModelConfig


def tune(bars: str) -> np.ndarray:
    """Each letter is a bar with its own melody, a semitone above the letter before."""
    tokens = tk.encode_controls({"tempo": "8", "length": "long"})
    for letter in bars:
        tokens.append(tk.ID["BAR"])
        for i, step in enumerate((0, 4, 7, 4)):
            note = 60 + ord(letter) - ord("A") + step
            tokens += [tk.ID[f"pos_{i * 8}"], tk.ID[f"p1_{note}"], tk.ID["dur_8"]]
    return np.array([*tokens, tk.ID["EOS"]], dtype=np.int16)


def points(bars: str, wish: str = "any") -> float:
    return rehearse.rewards(plan.annotate(tune(bars), ("plan", "chords")).tolist(), wish).sum()


def test_a_returning_melody_beats_wandering_and_standing_still():
    assert points("ABCDABCDEFGHABIJ") > points("ABCDEFGHIJKLMNOP") > points("AAAAAAAAAAAAAAAA")


def test_more_returns_than_asked_for_do_not_pay():
    much, little = "ABABABABABABABAB", "ABCDEFGHABIJKLMN"
    assert points(much, "rare") < points(little, "rare")
    assert points(much, "rare") < points(much, "often")


def test_silent_bars_are_not_returns():
    silent = tk.encode_controls({"tempo": "8", "length": "long"})
    silent += [tk.ID["BAR"], tk.ID["pos_0"], tk.ID["tr_40"], tk.ID["dur_32"]] * 16
    assert rehearse.rewards([*silent, tk.ID["EOS"]]).sum() < 0


def test_chances_match_what_is_played_and_only_cover_allowed_tokens():
    size = {"context": 200, "dim": 32, "layers": 1, "heads": 2, "hidden": 48}
    model = ChipClimber(ModelConfig(vocab=len(tk.VOCAB), extras=tk.EXTRAS, **size)).eval()
    made = plan.annotate(song("ABA"), tk.EXTRAS).tolist()[:-1]
    arrays = rehearse.lay_out([made], np.ones((1, rehearse.BARS)), tk.EXTRAS)
    tokens, open_, calm, _, counts = map(torch.from_numpy, arrays)
    chances = rehearse.chances(model, tokens, open_, calm)
    chosen = chances.gather(-1, tokens[:, 1:, None])[0, :, 0]
    start = len(tk.controls_for(tk.EXTRAS))
    assert (chosen[start:] > -100).all()
    assert (chosen[start:][~counts[0, start:]] == 0).all()
    assert (chances.exp().sum(-1) - 1).abs().max() < 1e-4
