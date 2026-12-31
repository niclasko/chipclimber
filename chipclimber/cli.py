"""Command line: chipclimber prepare | scores | train | generate | evaluate | export | words | collection | serve.

To fine-tune on the best-loved tunes: studio, or its steps: hits | compare.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import random
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import tokenizer as tk

CHECKPOINT = Path("runs/chipclimber/best.pt")


class _Handler(http.server.SimpleHTTPRequestHandler):
    data = Path("data")

    def do_GET(self):
        """Adds the original songs under /local/. Only this computer can reach the server."""
        url = urlsplit(self.path)
        if not url.path.startswith("/local/"):
            return super().do_GET()
        from .collection import original
        from .scores import arranged

        found = None
        if url.path == "/local/ping" and (self.data / "nesmdb_midi").exists():
            found = True
        elif url.path == "/local/song":
            found = original(self.data, parse_qs(url.query).get("name", [""])[0])
        elif url.path == "/local/score" and (self.data / "pdmx" / "tokens.npz").exists():
            index = parse_qs(url.query).get("name", [""])[0]
            found = arranged(self.data / "pdmx", int(index)) if index.isdecimal() else None
        if found is None:
            return self.send_error(404)
        body = json.dumps(found).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always show the latest edit
        super().end_headers()


def _controls(args) -> dict[str, str]:
    return {
        "scene": args.scene,
        "key": f"{random.randrange(12)}_{args.mode}",
        **{name: getattr(args, name) for name in tk.TRAITS},
        "tempo": str(tk.tempo_index(3600 / (4 * args.bpm))),
        "energy": args.energy,
        "length": "long",
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="chipclimber", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(
            name, help=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        sub.add_argument("--data", type=Path, default=Path("data"), help="dataset folder")
        sub.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
        return sub

    command("prepare", "download and tokenize the dataset")

    command("scores", "rearrange the public domain scores in data/pdmx for the four voices")

    p = command("train", "train a model within a time budget")
    p.add_argument("--minutes", type=float, default=45)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dim", type=int, default=320)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=5)
    p.add_argument("--hidden", type=int, default=864)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--context", type=int, default=1536)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ternary", action="store_true", help="only use the weights -1, 0 and +1")
    p.add_argument("--extras", nargs="*", choices=tk.EXTRAS, default=[], help="notes to itself")
    p.add_argument("--start-from", type=Path, help="begin with the weights of this checkpoint")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")

    p = command("rehearse", "reward a planning model for bringing its melodies back")
    p.add_argument("--minutes", type=float, default=70)
    p.add_argument("--start-from", type=Path, required=True, help="the model that practises")
    p.add_argument("--seed", type=int, default=0)

    p = command("generate", "write new songs as MIDI files")
    p.add_argument("--scene", choices=tk.SCENES, default="stage")
    p.add_argument("--mode", choices=tk.MODES, default="minor")
    p.add_argument("--energy", choices=tk.ENERGIES, default="busy")
    for trait, (_, names) in tk.TRAITS.items():
        p.add_argument(f"--{trait}", choices=("any", *names), default="any")
    p.add_argument("--bpm", type=float, default=130, help="82 to 164")
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.1)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", type=Path, default=Path("songs"))

    command("evaluate", "score on unseen games and check for copied melodies")

    p = command("export", "write the browser model")
    p.add_argument("--out", type=Path, default=Path("docs/model.bin"))

    command("words", "learn which words suit which music, for the web app")

    command("collection", "describe the training songs, for the web app")

    p = command("serve", "run the web app locally")
    p.add_argument("--port", type=int, default=8000)

    def improving(name: str, text: str) -> argparse.ArgumentParser:
        sub = command(name, text)
        sub.add_argument("--out", type=Path, default=Path("runs/hits"))
        sub.add_argument("--attached", type=int, metavar="PORT", help="stop when the studio stops")
        return sub

    p = improving("studio", "improve the model step by step in your browser")
    p.add_argument("--port", type=int, default=8010)

    p = improving("hits", "fine-tune on the best-loved tunes, listed in hits.txt")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4)

    improving("compare", "measure the old and the tuned model on fresh requests")

    args = parser.parse_args()

    if args.command == "prepare":
        from .data import prepare

        prepare(args.data)
    elif args.command == "scores":
        from .scores import prepare

        prepare(args.data / "pdmx")
    elif args.command == "train":
        from .data import prepare
        from .train import train

        if not (args.data / "tokens.npz").exists():
            prepare(args.data)
        size = ("dim", "layers", "heads", "hidden", "dropout", "context", "ternary", "extras")
        train(
            args.data,
            args.checkpoint.parent,
            args.minutes,
            args.batch,
            args.lr,
            args.device,
            args.seed,
            args.resume,
            args.start_from,
            **{name: getattr(args, name) for name in size},
        )
    elif args.command == "rehearse":
        from .rehearse import rehearse

        rehearse(args.data, args.start_from, args.checkpoint.parent, args.minutes, seed=args.seed)
    elif args.command == "generate":
        from .generate import generate
        from .model import load, pick_device

        model = load(args.checkpoint, pick_device())
        songs = generate(
            model, [_controls(args)] * args.count, args.bars, args.temperature, seed=args.seed
        )
        args.out.mkdir(parents=True, exist_ok=True)
        for i, song in enumerate(songs, 1):
            path = args.out / f"{args.scene}_{args.mode}_{i:02d}.mid"
            tk.write_midi(tk.decode(song), path)
            print(path)
    elif args.command == "evaluate":
        from .generate import adherence, generate, originality, random_controls
        from .model import load, pick_device
        from .train import held_out_rows, validate

        model = load(args.checkpoint, pick_device())
        device = model.embed.weight.device
        for split in ("valid", "test"):
            rows = held_out_rows(
                args.data, split, model.config.context, device, tuple(model.config.extras)
            )
            print(f"{split} loss {validate(model, rows):.4f}", flush=True)
        model.eval()
        controls = random_controls(120)
        songs = generate(model, controls, bars=16, seed=0)
        for name, value in adherence(controls, songs).items():
            print(f"{name:32s} {value:.2f}", flush=True)
        report = originality(args.data, songs)
        for name, value in report.items():
            print(f"{name:20s} {value:.1%} of phrases also in training data")
    elif args.command == "export":
        from .export import export

        size = export(args.checkpoint, args.out, args.data / "games.json")
        print(f"{args.out}: {size / 1e6:.1f} MB")
    elif args.command == "words":
        from .words import learn_words

        print(f"docs/words.json: {learn_words(args.data, Path('docs/words.json'))} words")
    elif args.command == "collection":
        from .collection import write_collection

        games, songs = write_collection(args.data, Path("docs/collection.json"))
        print(f"docs/collection.json: {songs} songs from {games} games")
        if (args.data / "pdmx" / "names.json").exists():
            from . import scores

            composers, songs = scores.write_collection(args.data / "pdmx", Path("docs/scores.json"))
            print(f"docs/scores.json: {songs} scores by {composers} composers")
    elif args.command == "serve":
        _Handler.data = args.data
        handler = functools.partial(_Handler, directory="docs")
        print(f"Open http://localhost:{args.port} (Ctrl+C to stop)")
        http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()
    elif args.command in ("studio", "hits", "compare"):
        _improve(args)


def _end_with_studio(port: int) -> None:
    """Leave soon after the studio on this port is gone, so no job keeps running unseen."""
    import os
    import socket
    import threading
    import time

    def watch():
        misses = 0
        while misses < 3:
            time.sleep(2)
            try:
                socket.create_connection(("127.0.0.1", port), timeout=5).close()
                misses = 0
            except OSError:
                misses += 1
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _improve(args) -> None:
    if args.attached:
        _end_with_studio(args.attached)
    if args.command == "studio":
        from .studio import run

        return run(args.data, args.checkpoint, args.out, args.port)
    from . import hits

    if args.command == "hits":
        print(f"Saved to {hits.tune(args.data, args.checkpoint, args.out, args.steps, lr=args.lr)}")
    else:
        from .taste import normal_taste

        new, taste = args.out / "best.pt", normal_taste(args.data, args.out)
        report = hits.compare(args.data, args.checkpoint, new, args.out, taste)
        for name in report["old"]:
            print(f"{name:28s} old {report['old'][name]:.3f}  new {report['new'][name]:.3f}")


if __name__ == "__main__":
    main()
