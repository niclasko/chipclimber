"""A page on this computer that improves the model step by step. All progress lives in files."""

from __future__ import annotations

import functools
import http.server
import json
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .. import hits
from .. import tokenizer as tk

HERE = Path(__file__).parent
JOBS = ("hits", "compare")
STATIC = {
    "/": ("studio.html", "text/html; charset=utf-8"),
    "/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
    "/fluent.min.js": ("fluent.min.js", "text/javascript; charset=utf-8"),
}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _playable(tokens: list[int]) -> dict:
    song = tk.decode(tokens)
    fields = (
        (tk.VOICES.index(n.voice), n.start, n.end - n.start, n.pitch, n.volume, n.duty, n.envelope)
        for n in song.notes
    )
    return {"step": song.step, "notes": list(fields)}


class Studio:
    def __init__(self, data: Path, checkpoint: Path, out: Path):
        self.data, self.checkpoint, self.out = data, checkpoint, out
        self.lock, self.port = threading.RLock(), 0
        self.job, self.name, self.began, self.stopped = None, None, 0.0, False
        out.mkdir(parents=True, exist_ok=True)

    def running(self) -> str | None:
        return self.name if self.job and self.job.poll() is None else None

    def start(self, name: str) -> bool:
        with self.lock:
            if self.running():
                return False
            command = [sys.executable, "-u", "-m", "chipclimber", name]
            command += ["--attached", self.port]  # the job ends when we stop answering
            command += ["--data", self.data, "--checkpoint", self.checkpoint, "--out", self.out]
            with (self.out / "job.log").open("wb") as log:
                self.job = subprocess.Popen(
                    [str(part) for part in command],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            self.name, self.began, self.stopped = name, time.time(), False
            return True

    def stop(self) -> None:
        with self.lock:
            if self.running():
                self.stopped = True
                self.job.kill()
                self.job.wait()

    def pairs(self) -> list[dict]:
        return _read(self.out / "compare.json") or []

    def choices(self) -> list[dict]:
        path = self.out / "choices.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        return [json.loads(line) for line in lines if line]

    def choose(self, number, choice) -> bool:
        with self.lock:
            if type(choice) not in (int, type(None)) or choice not in (0, 1, None):
                return False
            if number not in [p["id"] for p in self.pairs()]:
                return False
            with (self.out / "choices.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"id": number, "choice": choice}) + "\n")
            return True

    def state(self) -> dict:
        with self.lock:
            running, failed, final = self.running(), None, None
            if self.job and not running and not self.stopped and self.job.returncode:
                log = (self.out / "job.log").read_text(encoding="utf-8", errors="replace")
                failed = {"job": self.name, "message": (log.strip().splitlines() or ["?"])[-1]}
            tuned, report = _read(self.out / "hits.json"), _read(self.out / "report.json")
            if report:
                pairs, choices = self.pairs(), self.choices()
                final = {"done": len({row["id"] for row in choices}), "total": len(pairs)}
                if final["done"] == final["total"]:  # telling earlier would spoil the blind test
                    final["tally"] = hits.tally(pairs, choices)
            return {
                "running": running,
                "failed": failed,
                "seconds_left": self._seconds_left(tuned) if running == "hits" else None,
                "hit_list": hits.hit_list(),
                "hits": tuned,
                "report": report,
                "final": final,
            }

    def _seconds_left(self, tuned) -> float | None:
        """Measured from the progress made since this job started."""
        log = [row for row in (tuned or {}).get("log", []) if row["time"] > self.began]
        if len(log) < 2:
            return None
        pace = (log[-1]["time"] - log[0]["time"]) / log[-1]["step"]
        return pace * (tuned["steps"] - log[-1]["step"])


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, studio: Studio, **kwargs):
        self.studio = studio
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if not self._local():
            return self.send_error(403)
        path = self.path.partition("?")[0]
        if path in STATIC:
            name, kind = STATIC[path]
            return self._send((HERE / name).read_bytes(), kind)
        if path == "/local/state":
            return self._json(self.studio.state())
        if path == "/local/hit":
            query = parse_qs(urlsplit(self.path).query)
            game, tune = (query.get(name, [""])[0] for name in ("game", "tune"))
            notes = hits.play_hit(self.studio.data, game, tune)
            return self._json(notes) if notes else self.send_error(404)
        if path == "/local/pairs":
            # Which model wrote what stays on this side, so the test is really blind.
            pairs = [
                {"id": p["id"], "songs": [_playable(s) for s in p["songs"]]}
                for p in self.studio.pairs()
            ]
            done = [row["id"] for row in self.studio.choices()]
            return self._json({"pairs": pairs, "done": done})
        return super().do_GET()

    def do_POST(self):
        # Other websites cannot send JSON here without permission, which is never given.
        if not self._local() or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        studio = self.studio
        try:
            row = json.loads(self.rfile.read(min(1000, int(self.headers["Content-Length"]))))
            if self.path == "/local/choice":
                fine = studio.choose(row["id"], row["choice"])
            elif self.path == "/local/start":
                fine = row["job"] in JOBS and studio.start(row["job"])
            elif self.path == "/local/stop":
                studio.stop()
                fine = True
            else:
                return self.send_error(404)
        except (AttributeError, KeyError, TypeError, ValueError):
            fine = False
        return self._json(studio.state()) if fine else self.send_error(400)

    def _local(self) -> bool:
        return self.headers.get("Host", "").rpartition(":")[0] in ("localhost", "127.0.0.1")

    def _json(self, value) -> None:
        self._send(json.dumps(value).encode(), "application/json")

    def _send(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


class _Server(http.server.ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would let two studios share one port


def serve(studio: Studio, port: int) -> http.server.ThreadingHTTPServer:
    docs = HERE.parent.parent / "docs"
    handler = functools.partial(Handler, studio=studio, directory=str(docs))
    server = _Server(("127.0.0.1", port), handler)
    studio.port = server.server_port
    return server


def run(data: Path, checkpoint: Path, out: Path, port: int) -> None:
    url = f"http://localhost:{port}"
    studio = Studio(data, checkpoint, out)
    try:
        server = serve(studio, port)
    except OSError:
        print(f"The studio seems to be open already: {url}")
        webbrowser.open(url)
        return
    print(f"Chipclimber Studio: {url}\nClose this window to stop. Progress is saved.", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.stop()
