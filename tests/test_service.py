"""Runs the jukebox service against an in-memory database. Needs Node.js 22+."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")

SETUP = """
import fs from "node:fs";
import { DatabaseSync } from "node:sqlite";
import service from "SERVICE";
import * as social from "SOCIAL";

const sqlite = new DatabaseSync(":memory:");
sqlite.exec(fs.readFileSync("SCHEMA", "utf8"));
const prepare = (sql, values = []) => ({
  bind: (...bound) => prepare(sql, bound),
  first: async () => sqlite.prepare(sql).get(...values) ?? null,
  all: async () => ({ results: sqlite.prepare(sql).all(...values) }),
  run: async () => ({ results: [], meta: { changes: Number(sqlite.prepare(sql).run(...values).changes) } }),
  sql,
});
const DB = { prepare, batch: (all) => Promise.all(all.map((s) => (s.sql.startsWith("SELECT") ? s.all() : s.run()))) };
const site = "https://niclasko.github.io";
async function ask(path, body, { from = "1.2.3.4", origin = site, raw } = {}) {
  const request = new Request("https://service.test" + path, {
    method: body || raw ? "POST" : "GET", body: raw ?? (body && JSON.stringify(body)),
    headers: { Origin: origin, "CF-Connecting-IP": from },
  });
  const response = await service.fetch(request, { DB });
  return [response.status, await response.json()];
}
const settings = { scene: "boss", mode: "minor", tonic: "9", tempo: "4", energy: "busy", register: "low" };
const song = { seed: 7, cart: "pocket", settings, title: 100, player: 5 };
const count = (table) => sqlite.prepare(`SELECT COUNT(*) AS n FROM ${table}`).get().n;
"""
for name, path in {
    "SERVICE": (ROOT / "service/worker.js").as_uri(),
    "SOCIAL": (ROOT / "docs/social.js").as_uri(),
    "SCHEMA": (ROOT / "service/schema.sql").as_posix(),
}.items():
    SETUP = SETUP.replace(f'"{name}"', f'"{path}"')


def run(folder: Path, script: str):
    (folder / "check.mjs").write_text(SETUP + script, encoding="utf-8")
    result = subprocess.run(
        ["node", "--no-warnings", str(folder / "check.mjs")],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_song_goes_in_once_and_comes_back_with_the_same_settings(tmp_path):
    first, again, listed = run(
        tmp_path,
        """
        const first = await ask("/songs", song), again = await ask("/songs", { ...song, title: 3 });
        console.log(JSON.stringify([first, again, await ask("/songs?sort=new")]));
        """,
    )
    assert first == [200, {"id": 1}]
    assert again == [200, {"id": 1, "already": True}]
    (saved,) = listed[1]["songs"]
    assert (saved["seed"], saved["cart"], saved["title"], saved["stars"]) == (7, "pocket", 100, 0)
    assert saved["settings"] == {
        "scene": "boss", "mode": "minor", "tonic": "9", "tempo": "4",
        "energy": "busy", "register": "low", "drums": "any", "touch": "any",
    }  # fmt: skip
    assert listed[1]["carts"] == [{"cart": "pocket", "songs": 1, "stars": 0}]


def test_story_settings_are_kept(tmp_path):
    listed = run(
        tmp_path,
        """
        await ask("/songs", { ...song, cart: "storyteller", settings: { ...settings, theme: "often" } });
        console.log(JSON.stringify(await ask("/songs?sort=new")));
        """,
    )
    (saved,) = listed[1]["songs"]
    assert (saved["settings"]["touch"], saved["settings"]["theme"]) == ("any", "often")


def test_nothing_that_is_not_on_a_list_is_stored(tmp_path):
    statuses, songs, times = run(
        tmp_path,
        """
        const tries = [
          { ...song, title: "rude words" }, { ...song, title: social.TITLES }, { ...song, player: -1 }, { ...song, player: "x" },
          { ...song, cart: "rude" }, { ...song, seed: 1.5 }, { ...song, seed: -1 }, { ...song, seed: "7" },
          { ...song, settings: { ...settings, scene: "rude" } }, { ...song, settings: { ...settings, tempo: 4 } },
          { ...song, settings: { ...settings, drums: ["any"] } }, { ...song, settings: null }, {},
        ].map((body) => ask("/songs", body));
        tries.push(ask("/times", { player: -1, time: 900 }), ask("/times", { player: 1, time: 100 }), ask("/times", { player: 1, time: "9" }));
        tries.push(ask("/songs", null, { raw: "rude" }), ask("/songs", null, { raw: "null" }), ask("/songs", null, { raw: " ".repeat(2000) }));
        tries.push(ask("/songs", song, { origin: "https://elsewhere.example" }), ask("/songs", song, { origin: "https://niclasko.github.io.evil.example" }));
        console.log(JSON.stringify([(await Promise.all(tries)).map(([status]) => status), count("songs"), count("times")]));
        """,
    )
    assert all(400 <= status < 500 for status in statuses), statuses
    assert songs == 0 and times == 2


def test_one_star_per_visitor_and_limits_per_day(tmp_path):
    stars, top, blocked, neighbour = run(
        tmp_path,
        """
        await ask("/songs", song);
        await ask("/songs", { ...song, seed: 8 });
        const stars = [];
        for (const from of ["1.1.1.1", "1.1.1.1", "2.2.2.2", "2001:db8:1:2::1", "2001:db8:1:2::9"]) stars.push((await ask("/songs/1/star", {}, { from }))[1].stars);
        stars.push((await ask("/songs/99/star", {}))[0]);
        const top = (await ask("/songs?sort=top"))[1].songs.map(({ id }) => id);
        let blocked = 0;
        for (let seed = 100; seed < 130; seed++) blocked += (await ask("/songs", { ...song, seed }))[0] === 429;
        console.log(JSON.stringify([stars, top, blocked, (await ask("/songs", { ...song, seed: 999 }, { from: "3.3.3.3" }))[0]]));
        """,
    )
    assert stars == [1, 1, 2, 3, 3, 404]
    assert top == [1, 2]
    assert blocked == 12 and neighbour == 200


def test_board_keeps_the_best_time_and_visitors_are_forgotten(tmp_path):
    board, visits, addresses = run(
        tmp_path,
        """
        await ask("/times", { player: 7, time: 1100 });
        await ask("/times", { player: 7, time: 1300 });
        const [, { times }] = await ask("/times", { player: 8, time: 900 });
        const stored = JSON.stringify(sqlite.prepare("SELECT * FROM visits").all());
        sqlite.exec("UPDATE visits SET day = '2020-01-01'; UPDATE keys SET day = '2020-01-01'");
        await service.scheduled({}, { DB });
        console.log(JSON.stringify([times.map((t) => [t.player, t.time]), count("visits") + count("keys"), stored.includes("1.2.3.4")]));
        """,
    )
    assert board == [[8, 900], [-1, 1050], [7, 1100], [-2, 1250]]
    assert visits == 0 and not addresses


def test_every_title_and_name_reads_well(tmp_path):
    titles, names, brothers = run(
        tmp_path,
        """
        const all = (n, of) => Array.from({ length: n }, (_, i) => of(i));
        const scenes = ["title", "stage", "boss", "overworld", "dungeon", "town", "space", "water", "ending", "victory", "gameover", "menu", "story"];
        for (const scene of scenes) for (const mode of ["major", "minor"]) for (let i = 0; i < 50; i++) {
          const n = social.titleFor({ scene, mode });
          if (!(n >= 0 && n < social.TITLES)) throw new Error(`${scene} ${n}`);
        }
        console.log(JSON.stringify([all(social.TITLES, social.titleOf), all(social.PLAYERS, social.playerOf), [-1, -2].map(social.playerOf)]));
        """,
    )
    for words in (titles, names):
        assert len(set(words)) == len(words) and not any("undefined" in w for w in words)
    assert brothers == ["Martin", "Niclas"]
