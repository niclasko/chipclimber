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

from .. import prefer
from .. import tokenizer as tk
from ..taste import normal_taste

HERE = Path(__file__).parent
REQUESTS, EACH, PAIRS = 500, 8, 24
ENOUGH = 60  # requests needed before listening makes sense
JOBS = ("pool", "tune", "compare")
SETS = {
    "taste": ("pairs.json", "choices.jsonl"),
    "final": ("compare.json", "compare_choices.jsonl"),
}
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
        self.counted: dict[Path, int] = {}  # pool files never change once written
        out.mkdir(parents=True, exist_ok=True)

    def _requests_in(self, path: Path) -> int:
        if path not in self.counted:
            self.counted[path] = len({row["request"] for row in _read(path)})
        return self.counted[path]

    def running(self) -> str | None:
        return self.name if self.job and self.job.poll() is None else None

    def start(self, name: str, fresh: bool = False) -> bool:
        with self.lock:
            if self.running():
                return False
            command = [sys.executable, "-u", "-m", "chipclimber", name]
            command += ["--attached", self.port]  # the job ends when we stop answering
            command += ["--data", self.data, "--checkpoint", self.checkpoint, "--out", self.out]
            if name == "tune" and fresh:
                command.append("--fresh")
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

    def pairs(self, which: str) -> list[dict]:
        with self.lock:
            path = self.out / SETS[which][0]
            if which == "taste" and not path.exists():
                pool = prefer.read_pool(self.out)
                taste = normal_taste(self.data, self.out)
                prefer.write_json(path, prefer.listening_pairs(pool, taste, PAIRS))
            return _read(path) or []

    def choices(self, which: str) -> list[dict]:
        return prefer.read_lines(self.out / SETS[which][1])

    def choose(self, which: str, number, choice) -> bool:
        with self.lock:
            if type(choice) not in (int, type(None)) or choice not in (0, 1, None):
                return False
            if number not in [p["id"] for p in self.pairs(which)]:
                return False
            prefer.append_lines(self.out / SETS[which][1], [{"id": number, "choice": choice}])
            return True

    def state(self) -> dict:
        with self.lock:
            running = self.running()
            files = sorted((self.out / "pool").glob("*.json"))
            done = sum(map(self._requests_in, files))
            failed = None
            if self.job and not running and not self.stopped and self.job.returncode:
                log = (self.out / "job.log").read_text(encoding="utf-8", errors="replace")
                failed = {"job": self.name, "message": (log.strip().splitlines() or ["?"])[-1]}
            tune, report, final = (
                _read(self.out / "tune.json"),
                _read(self.out / "report.json"),
                None,
            )
            if report:
                final = self._heard("final")
                if final["done"] == final["total"]:  # telling earlier would spoil the blind test
                    final["tally"] = prefer.tally(self.pairs("final"), self.choices("final"))
            return {
                "running": running,
                "failed": failed,
                "seconds_left": self._seconds_left(running, files, done, tune),
                "pool": {"done": done, "total": REQUESTS, "each": EACH, "enough": ENOUGH},
                "taste": self._heard("taste"),
                "tune": tune,
                "report": report,
                "final": final,
            }

    def _seconds_left(self, running, files, done, tune) -> float | None:
        """Measured from the progress made since this job started."""
        points = []
        if running == "pool":
            total, at = REQUESTS, done
            for file in reversed(files):
                points.append((file.stat().st_mtime, at))
                at -= self._requests_in(file)
        elif running == "tune" and tune:
            total = tune["steps"]
            points = [(row["time"], row["step"]) for row in reversed(tune["log"])]
        points = [p for p in points if p[0] > self.began]
        if len(points) < 2:
            return None
        (last, now), (first, before) = points[0], points[-1]
        return (last - first) / (now - before) * (total - now)

    def _heard(self, which: str) -> dict:
        pairs = _read(self.out / SETS[which][0])
        done = {row["id"] for row in self.choices(which)}
        return {"done": len(done), "total": len(pairs) if pairs else PAIRS}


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
        if path.startswith("/local/pairs/") and (which := path.rpartition("/")[2]) in SETS:
            # Which model wrote what stays on this side, so the test is really blind.
            pairs = [
                {"id": p["id"], "songs": [_playable(s) for s in p["songs"]]}
                for p in self.studio.pairs(which)
            ]
            done = [row["id"] for row in self.studio.choices(which)]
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
                fine = row["set"] in SETS and studio.choose(row["set"], row["id"], row["choice"])
            elif self.path == "/local/start":
                fine = row["job"] in JOBS and studio.start(row["job"], bool(row.get("fresh")))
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
