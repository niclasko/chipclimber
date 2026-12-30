"""Checks that the JavaScript in docs/ agrees with the Python it mirrors. Needs Node.js 22+."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from chipclimber import plan
from chipclimber import tokenizer as tk
from chipclimber.export import export
from chipclimber.generate import Grammar
from chipclimber.model import ChipClimber, ModelConfig, save

DOCS = Path(__file__).parent.parent / "docs"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")


def run_node(folder: Path, script: str, *arguments):
    file = folder / "check.mjs"
    imports = "".join(
        f'import * as {name} from "{(DOCS / name).as_uri()}.js";\n'
        for name in ("engine", "prompt", "ideas", "game", "cartridges")
    )
    file.write_text('import fs from "node:fs";\n' + imports + script, encoding="utf-8")
    result = subprocess.run(
        ["node", str(file), *map(str, arguments)],
        check=False,
        capture_output=True,
        text=True,
        cwd=folder,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module", params=[False, True], ids=["full", "ternary"])
def exported(tmp_path_factory, request):
    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("browser")
    size = {"context": 64, "dim": 32, "layers": 2, "heads": 2, "hidden": 48}
    config = ModelConfig(vocab=tk.BASE_SIZE, ternary=request.param, **size)
    model = ChipClimber(config).eval()
    for parameter in model.parameters():  # larger weights make differences easy to see
        if parameter.dim() == 2:
            parameter.data *= 5
    save(model, folder / "model.pt")
    export(folder / "model.pt", folder / "model.bin")
    for (
        name,
        parameter,
    ) in model.named_parameters():  # round like the exporter, to compare only the math
        if parameter.dim() == 2 and not (request.param and name.startswith("blocks.")):
            scale = parameter.data.abs().amax(1, keepdim=True) / 127
            parameter.data = (parameter.data / scale).round() * scale
    return folder, model


def test_every_local_file_carries_the_same_version():
    """Browsers cache for ten minutes. Raise ?v= everywhere in docs/ whenever a file there changes."""
    names = r'"(?:\./)?[a-z]+\.(?:js|css|bin|json)(\?v=\d+)?"'
    found = {
        (path.name, version)
        for path in [*DOCS.glob("*.html"), *DOCS.glob("*.js")]
        for version in re.findall(names, path.read_text(encoding="utf-8"))
    }
    assert len({version for _, version in found}) == 1 and "" not in {v for _, v in found}


LOAD = """
const file = fs.readFileSync("model.bin");
const model = engine.parseModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
"""


@pytest.mark.parametrize("sequences", [1, 2])
def test_browser_engine_matches_pytorch(exported, sequences):
    folder, model = exported
    tokens = torch.randint(5, tk.BASE_SIZE, (1, 50))
    script = f"""{LOAD}
    const transformer = new engine.Transformer(model, {sequences});
    const all = {tokens[0].tolist()}.map((t) => [...transformer.step(...Array({sequences}).fill(t)).at(-1)]);
    console.log(JSON.stringify(all));
    """
    theirs = np.array(run_node(folder, script))
    ours = model(tokens)[0].detach().numpy()
    np.testing.assert_allclose(theirs, ours, atol=1e-3)


def test_every_cartridge_plays(tmp_path):
    script = f"""
    const lengths = cartridges.CARTRIDGES.map(({{ file, size }}) => {{
      const data = fs.readFileSync("{DOCS.as_posix()}/" + file.split("?")[0]);
      const model = engine.parseModel(data.buffer.slice(data.byteOffset, data.byteOffset + data.length));
      const bars = [...engine.compose(model, new engine.Transformer(model, 2), {{ controls: {{}}, bars: 2, seed: 1 }})];
      return [bars.length, size === `${{(data.length / 1e6).toFixed(1)}} MB`];
    }});
    console.log(JSON.stringify(lengths));
    """
    results = run_node(tmp_path, script)
    assert len(results) >= 2 and all(result == [2, True] for result in results)


def test_browser_grammar_matches_python(exported):
    folder, _ = exported
    rng, grammar = np.random.default_rng(0), Grammar(3)
    walk, expected = [], []
    while not grammar.done:
        allowed = np.flatnonzero(grammar.allowed())
        expected.append(allowed.tolist())
        # Favour higher ids now and then so the walk moves through bars instead of stalling.
        walk.append(int(rng.choice(allowed)))
        grammar.push(walk[-1])
    script = f"""{LOAD}
    const grammar = new engine.Grammar(model.vocab, 3);
    const ids = model.vocab.map((_, i) => i);
    console.log(JSON.stringify({walk}.map((token) => {{
      const allowed = ids.filter((id) => grammar.allows(id));
      grammar.push(token);
      return allowed;
    }})));
    """
    assert run_node(folder, script) == expected


@pytest.fixture(scope="module")
def planner(tmp_path_factory):
    torch.manual_seed(1)
    folder = tmp_path_factory.mktemp("planner")
    size = {"context": 700, "dim": 32, "layers": 2, "heads": 2, "hidden": 48}
    model = ChipClimber(ModelConfig(vocab=len(tk.VOCAB), extras=tk.EXTRAS, **size)).eval()
    for parameter in model.parameters():
        if parameter.dim() == 2:
            parameter.data *= 5
            scale = parameter.data.abs().amax(1, keepdim=True) / 127
            parameter.data = (parameter.data / scale).round() * scale
    save(model, folder / "model.pt")
    export(folder / "model.pt", folder / "model.bin")
    rng, grammar = np.random.default_rng(3), Grammar(6, extras=tk.EXTRAS)
    labels = {"tempo": "8", "length": "long", "theme": "often", "build": "rises"}
    song = tk.encode_controls(labels, extras=tk.EXTRAS)
    while not grammar.done:
        song.append(int(rng.choice(np.flatnonzero(grammar.allowed()))))
        grammar.push(song[-1])
    return folder, model, song[: size["context"]]


def test_planning_models_compute_the_same_in_the_browser(planner):
    folder, model, song = planner
    script = f"""{LOAD}
    const transformer = new engine.Transformer(model, 2), recall = new engine.Recall(model.vocab);
    const cues = [], last = [];
    for (const token of {song}) {{
      transformer.cue = recall.push(token);
      cues.push(transformer.cue ?? {plan.NO_CUE});
      last.push([...transformer.step(token, token)[1]].slice(0, 40));
    }}
    console.log(JSON.stringify([cues, last]));
    """
    cues, theirs = run_node(folder, script)
    assert cues == plan.cues([song])[0] and any(c != plan.NO_CUE for c in cues)
    ours = model(torch.tensor([song]))[0, :, :40].detach().numpy()
    np.testing.assert_allclose(theirs, ours, atol=2e-3)


def test_browser_composes_by_the_python_rules(planner):
    folder, _, _ = planner
    script = f"""{LOAD}
    const tokens = [];
    const onToken = (text) => tokens.push(text);
    const song = engine.compose(model, new engine.Transformer(model, 2), {{ controls: {{ tempo: "8", length: "long" }}, bars: 5, seed: 4, onToken }});
    for (const bar of song) tokens.push("");
    console.log(JSON.stringify(tokens.filter(Boolean)));
    """
    grammar = Grammar(5, extras=tk.EXTRAS)
    for text in run_node(folder, script):
        assert grammar.allowed()[tk.ID[text]], text
        grammar.push(tk.ID[text])


def test_tempo_buckets_agree(tmp_path):
    speeds = [82, 97, 110, 128.5, 145, 163]
    script = f"console.log(JSON.stringify({speeds}.map(prompt.bpmToTempo)));"
    assert run_node(tmp_path, script) == [tk.tempo_index(900 / s) for s in speeds]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("final boss, fast and angry", {"scene": "boss", "mode": "minor", "energy": "frantic"}),
        ("calm underwater", {"scene": "water", "energy": "calm"}),
        ("ice climber", {"scene": "stage", "mode": "major", "energy": "busy"}),
        ("game over", {"scene": "gameover", "mode": "minor"}),
        ("happy town at 100 bpm", {"scene": "town", "mode": "major", "bpm": 100}),
        ("something like Dragon Quest", {"mode": "major", "energy": "calm", "bpm": 113}),
    ],
)
def test_prompts(tmp_path, text, expected):
    games = {"Dragon Quest": {"scene": "town", "mode": "major", "energy": "calm", "tempo": "9"}}
    options = f"{{ games: {json.dumps(games)}, random: () => 0.5 }}"
    result = run_node(
        tmp_path, f"console.log(JSON.stringify(prompt.interpret({json.dumps(text)}, {options})));"
    )
    assert {key: result[key] for key in expected} == expected


def test_words_push_traits_and_leave_the_rest_open(tmp_path):
    script = """
    const traits = (text) => prompt.interpret(text, { random: () => 0.5 }).traits;
    console.log(JSON.stringify(["spooky", "happy", "calm", "not calm", "table"].map(traits)));
    """
    spooky, happy, calm, not_calm, table = run_node(tmp_path, script)
    assert spooky == {"register": "low", "touch": "long"}
    assert happy == {"touch": "short"}
    assert calm == {"drums": "none", "touch": "long"}
    assert not_calm == {"drums": "heavy", "touch": "short"}
    assert table == {}


def test_story_words_only_count_for_cartridges_that_know_them(tmp_path):
    script = """
    const read = (text, story) => prompt.interpret(text, { story, random: () => 0.5 });
    const texts = ["catchy", "jazzy", "not catchy", "steady march", "happy town"];
    console.log(JSON.stringify([texts.map((t) => read(t, true).traits), texts.map((t) => read(t, false)), read("catchy jazzy", false)]));
    """
    story, plain, unknown = run_node(tmp_path, script)
    assert story[0] == {"theme": "often"} and story[2] == {"theme": "rare"}
    assert story[1] == {"bass": "restless", "rhythm": "offbeat"}
    assert story[3]["bass"] == "steady" and story[3]["rhythm"] == "straight"
    assert story[4] == plain[4]["traits"]
    assert not {"theme", "bass", "rhythm"} & {name for p in plain for name in p["traits"]}
    assert unknown["understood"] == []


def test_learned_words_fill_gaps_but_never_overrule_the_list(tmp_path):
    script = """
    const learned = { lighthouse: [7, 0.4, -0.3], boss: [7, 9, 0] };
    const scene = (text) => prompt.interpret(text, { learned, random: () => 0.5 }).scene;
    console.log(JSON.stringify(["old lighthouse", "boss", "lighthouse boss"].map(scene)));
    """
    assert run_node(tmp_path, script) == ["water", "boss", "boss"]


def test_invented_ideas_are_understood_and_keep_their_mood(tmp_path):
    script = """
    const random = engine.randomFrom(1);
    const learned = JSON.parse(fs.readFileSync(process.argv[2]));
    const problems = [];
    for (let i = 0; i < 400; i++) {
      const idea = ideas.invent(random);
      const { decided, mode } = prompt.interpret(idea, { learned, random });
      const happy = /happy|cheerful|sunny|silly|bouncy|playful|heroic|glorious|peaceful|warm|sweet/.test(idea);
      const sad = /spooky|haunted|gloomy|angry|dark|evil|lonely|sad|melancholic/.test(idea);
      const wrong = (happy && mode === "minor") || (sad && mode === "major");
      if (wrong || !decided.includes("scene") || !decided.includes("mode")) problems.push(`${idea}: ${mode} ${decided}`);
    }
    console.log(JSON.stringify([...new Set(problems)]));
    """
    assert run_node(tmp_path, script, DOCS / "words.json") == []


def test_climb_along_rewards_jumping_on_the_beat(tmp_path):
    script = """
    const notes = Array.from({ length: 16 }, (_, i) => ({ voice: 0, start: i * 2, pitch: 60 + i }));
    const play = (press) => {
      const g = new game.Game({ players: 1, energy: "busy", barSeconds: 2, notesAt: () => notes });
      const times = [0, 1, 2].flatMap((f) => g.crystals(f).map((c) => (f + c.at) * 2));
      const presses = times.map(press).filter((t) => t !== null);
      for (let now = 0; now < 6; now += 1 / 60) {
        while (presses.length && presses[0] <= now) g.jump(0, presses.shift() / 2, now);
        g.update(now / 2, now);
      }
      return [g.caught[0], g.total];
    };
    const crystals = game.pickCrystals(notes, 2, "busy");
    const gaps = crystals.slice(1).map((c, i) => (c.at - crystals[i].at) * 2);
    console.log(JSON.stringify({
      gap: Math.min(...gaps), last: crystals.at(-1).at,
      good: play((t) => t - 0.15), late: play((t) => t + 0.06), early: play((t) => t - 0.5), idle: play(() => null),
    }));
    """
    result = run_node(tmp_path, script)
    assert result["gap"] >= 0.8 and result["last"] <= 0.75
    for timing in ("good", "late"):
        caught, total = result[timing]
        assert caught == total >= 5
    assert result["early"][0] == 0 and result["idle"][0] == 0


def test_not_fast_is_slower_than_fast(tmp_path):
    script = """
    const bpm = (text) => prompt.interpret(text, { random: () => 0.5 }).bpm;
    console.log(JSON.stringify([bpm("not too fast"), bpm("song"), bpm("fast")]));
    """
    slow, normal, fast = run_node(tmp_path, script)
    assert slow < normal < fast
