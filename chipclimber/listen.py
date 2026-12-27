"""A blind listening page on this computer: play two songs, pick the better one."""

from __future__ import annotations

import functools
import http.server
import json
from pathlib import Path

from . import tokenizer as tk
from .prefer import append_lines, read_lines


def _playable(tokens: list[int]) -> dict:
    song = tk.decode(tokens)
    fields = (
        (tk.VOICES.index(n.voice), n.start, n.end - n.start, n.pitch, n.volume, n.duty, n.envelope)
        for n in song.notes
    )
    return {"step": song.step, "notes": list(fields)}


class _Listen(http.server.SimpleHTTPRequestHandler):
    pairs: list[dict] = []
    choices = Path()

    def do_GET(self):
        if self.path == "/":
            page = Path(__file__).with_name("listen.html").read_bytes()
            return self._send(page, "text/html; charset=utf-8")
        if self.path == "/local/pairs":
            # Which model wrote what stays on this side, so the test is really blind.
            pairs = [
                {"id": p["id"], "songs": [_playable(s) for s in p["songs"]]} for p in self.pairs
            ]
            done = [row["id"] for row in read_lines(self.choices)]
            return self._send(json.dumps({"pairs": pairs, "done": done}).encode())
        return super().do_GET()

    def do_POST(self):
        # Other websites cannot send JSON here without permission, which this server never gives.
        if self.path != "/local/choice" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(404)
        try:
            row = json.loads(self.rfile.read(min(1000, int(self.headers["Content-Length"]))))
            number, choice = row["id"], row["choice"]
        except (KeyError, TypeError, ValueError):
            return self.send_error(400)
        if number not in [p["id"] for p in self.pairs] or choice not in (0, 1, None):
            return self.send_error(400)
        append_lines(self.choices, [{"id": number, "choice": choice}])
        return self._send(b"{}")

    def _send(self, body: bytes, kind: str = "application/json"):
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


def listen_server(pairs: list[dict], choices: Path, port: int) -> http.server.ThreadingHTTPServer:
    handler = type("Listen", (_Listen,), {"pairs": pairs, "choices": choices})
    return http.server.ThreadingHTTPServer(
        ("127.0.0.1", port), functools.partial(handler, directory="docs")
    )
