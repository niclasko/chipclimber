"""Command line: chipclimber prepare | train | generate | evaluate | export | words | serve."""

from __future__ import annotations

import argparse
import functools
import http.server
import random
from pathlib import Path

from . import tokenizer as tk

CHECKPOINT = Path("runs/chipclimber/best.pt")


class _Handler(http.server.SimpleHTTPRequestHandler):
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
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")

    p = command("generate", "write new songs as MIDI files")
    p.add_argument("--scene", choices=tk.SCENES, default="stage")
    p.add_argument("--mode", choices=tk.MODES, default="minor")
    p.add_argument("--energy", choices=tk.ENERGIES, default="busy")
    for trait, (_, names) in tk.TRAITS.items():
        p.add_argument(f"--{trait}", choices=("any", *names), default="any")
    p.add_argument("--bpm", type=float, default=130, help="82 to 164")
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", type=Path, default=Path("songs"))

    command("evaluate", "score on unseen games and check for copied melodies")

    p = command("export", "write the browser model")
    p.add_argument("--out", type=Path, default=Path("docs/model.bin"))

    command("words", "learn which words suit which music, for the web app")

    p = command("serve", "run the web app locally")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "prepare":
        from .data import prepare

        prepare(args.data)
    elif args.command == "train":
        from .data import prepare
        from .train import train

        if not (args.data / "tokens.npz").exists():
            prepare(args.data)
        size = ("dim", "layers", "heads", "hidden", "dropout", "context")
        train(
            args.data,
            args.checkpoint.parent,
            args.minutes,
            args.batch,
            args.lr,
            args.device,
            args.seed,
            args.resume,
            **{name: getattr(args, name) for name in size},
        )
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
            rows = held_out_rows(args.data, split, model.config.context, device)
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
    elif args.command == "serve":
        handler = functools.partial(_Handler, directory="docs")
        print(f"Open http://localhost:{args.port} (Ctrl+C to stop)")
        http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
