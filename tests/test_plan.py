"""The notes a model writes to itself: bar plans, chords and story labels."""

import numpy as np
import pytest
import torch

from chipclimber import data, plan
from chipclimber import tokenizer as tk
from chipclimber.generate import Grammar, generate
from chipclimber.model import ChipClimber, ModelConfig, load, save, start_weights


def song(bars: str) -> np.ndarray:
    """Each letter is a bar with its own melody over a bass note."""
    tokens = tk.encode_controls({"key": "0_major", "tempo": "8", "length": "long"})
    for letter in bars:
        base = 60 + 5 * (ord(letter) - ord("A"))
        tokens.append(tk.ID["BAR"])
        for i, step in enumerate((0, 4, 7, 4)):
            tokens += [tk.ID[f"pos_{i * 8}"], tk.ID[f"p1_{base + step}"], tk.ID["dur_8"]]
            if i == 0:
                tokens += [tk.ID[f"tr_{base - 24}"], tk.ID["dur_32"]]
    return np.array([*tokens, tk.ID["EOS"]], dtype=np.int16)


def words(tokens, kind: str) -> list[str]:
    names = [tk.VOCAB[t] for t in tokens]
    return [n.partition("_")[2] for n in names if n.startswith(f"{kind}_")]


def test_plan_names_the_bar_that_returns_and_its_chord():
    noted = plan.annotate(song("ABAC"), tk.EXTRAS)
    assert words(noted, "at") == ["0", "1", "2", "3"]
    assert words(noted, "like") == ["new", "new", "0", "new"]
    assert words(noted, "chord") == ["0_major", "5_major", "0_major", "10_major"]
    assert tk.decode(noted.tolist()).notes == tk.decode(song("ABAC").tolist()).notes


def test_cutting_the_start_keeps_the_plan_true():
    noted = plan.annotate(song("ABABCA"), ("plan",))
    bars = np.flatnonzero(noted == tk.ID["BAR"])
    cut = plan.renumber(noted[bars[1] :])
    assert words(cut, "at") == ["0", "1", "2", "3", "4"]
    assert words(cut, "like") == ["new", "new", "0", "new", "1"]


def test_long_songs_count_from_zero_again():
    noted = plan.annotate(song("ABCD" * 12), ("plan",))
    cut = plan.renumber(noted[np.flatnonzero(noted == tk.ID["BAR"])[7] :])
    at, like = words(cut, "at"), words(cut, "like")
    assert at[31:34] == ["31", "0", "1"]
    distances = {(int(a) - int(b)) % 32 for a, b in zip(at, like, strict=True) if b != "new"}
    assert distances == {4}


def test_training_batches_transpose_the_chords_too():
    batches = data.Batches([song("ABAC")], 80, 4, extras=tk.EXTRAS)
    for row in next(batches):
        row = row[: list(row).index(tk.ID["EOS"])] if tk.ID["EOS"] in row else row
        roots = [int(c.split("_")[0]) for c in words(row, "chord")]
        firsts = [int(p) % 12 for p in words(row, "tr")]
        assert roots[: len(firsts)] == firsts[: len(roots)]


def test_a_returning_bar_is_cued_by_the_bar_it_returns_to():
    noted = plan.annotate(song("ABA"), ("plan", "recall")).tolist()
    cued = plan.cues([noted])[0]
    third = [i for i, t in enumerate(noted) if t == tk.ID["BAR"]][2]
    assert set(cued[: third + 2]) == {plan.NO_CUE}
    assert cued[third + 2 : -2] == noted[third + 3 : -1]  # an exact return is foretold exactly
    assert cued[-2] == tk.ID["BAR"]


def test_cues_skip_ahead_when_the_melody_varies():
    noted = plan.annotate(song("ABA"), ("plan", "recall")).tolist()
    third = [i for i, t in enumerate(noted) if t == tk.ID["BAR"]][2]
    recall = plan.Recall()
    for token in noted[: third + 3]:
        recall.push(token)
    assert tk.VOCAB[recall.push(tk.ID["pos_12"])] == "pos_16"


def test_one_step_at_a_time_gives_the_same_answer_as_a_whole_song():
    extras = tk.EXTRAS
    size = {"context": 120, "dim": 32, "layers": 2, "heads": 2, "hidden": 48}
    model = ChipClimber(ModelConfig(vocab=len(tk.VOCAB), extras=extras, **size)).eval()
    tokens = torch.tensor(plan.annotate(song("ABAB"), extras)[None].astype(int))
    whole, cache, recall = model(tokens), model.new_cache(), plan.Recall()
    prefix = 1 + len(tk.controls_for(extras))
    model(tokens[:, :prefix], cache)
    for i, token in enumerate(tokens[0].tolist()[prefix:], start=prefix):
        step = model(tokens[:, i : i + 1], cache, torch.tensor([[recall.push(token)]]))
        torch.testing.assert_close(step[0, 0], whole[0, i], atol=1e-5, rtol=1e-4)


def test_the_reminder_follows_each_song_in_a_packed_row():
    size = {"context": 200, "dim": 32, "layers": 1, "heads": 2, "hidden": 48}
    model = ChipClimber(ModelConfig(vocab=len(tk.VOCAB), extras=tk.EXTRAS, **size)).eval()
    one, two = (plan.annotate(song(bars), tk.EXTRAS).astype(int) for bars in ("ABCD", "AAAA"))
    packed = model.remind(torch.tensor(np.concatenate([one, two]))[None])[0]
    alone = [model.remind(torch.tensor(s)[None])[0] for s in (one, two)]
    torch.testing.assert_close(packed, torch.cat(alone))
    assert not torch.allclose(alone[0][-1], alone[1][-1])


@pytest.mark.parametrize("extras", [("plan",), ("plan", "chords"), ("plan", "recall"), tk.EXTRAS])
def test_composing_follows_the_rules_and_starts_from_an_older_model(tmp_path, extras):
    size = {"context": 200, "dim": 32, "layers": 1, "heads": 2, "hidden": 48}
    old = ChipClimber(ModelConfig(vocab=tk.BASE_SIZE, **size))
    save(old, tmp_path / "old.pt")
    model = ChipClimber(ModelConfig(vocab=len(tk.VOCAB), extras=extras, **size))
    start_weights(model, tmp_path / "old.pt")
    assert torch.equal(model.embed.weight[: tk.BASE_SIZE], old.embed.weight)
    save(model, tmp_path / "new.pt")
    for made in generate(
        load(tmp_path / "new.pt"),
        [{"tempo": "8", "length": "long", "theme": "often"}] * 2,
        bars=3,
        seed=1,
    ):
        grammar = Grammar(3, extras=extras)
        for token in made[1 + len(tk.controls_for(extras)) :]:
            assert grammar.allowed()[token], tk.VOCAB[token]
            grammar.push(token)
        assert (
            words(made, "at")
            == [str(i) for i in range(made.count(tk.ID["BAR"]))][: len(words(made, "at"))]
        )
        assert bool(words(made, "chord")) == ("chords" in extras)
