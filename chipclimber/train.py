"""Train within a time budget, keeping the checkpoint that scores best on held-out games."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from . import tokenizer as tk
from .model import ChipClimber, ModelConfig, pick_device, save, start_weights


def half_precision() -> torch.dtype:
    """bfloat16 where the GPU really has it. Older cards such as the T4 only emulate it, slowly."""
    native = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if native else torch.float16


def loss_of(model: ChipClimber, rows: torch.Tensor) -> torch.Tensor:
    on_gpu = rows.device.type == "cuda"
    with torch.autocast(rows.device.type, half_precision() if on_gpu else None, enabled=on_gpu):
        logits = model(rows[:, :-1])
    return F.cross_entropy(logits.float().flatten(0, 1), rows[:, 1:].flatten())


@torch.no_grad()
def validate(model: ChipClimber, rows: torch.Tensor) -> float:
    model.eval()
    losses = [loss_of(model, chunk).item() for chunk in rows.split(8)]
    model.train()
    return sum(losses) / len(losses)


def held_out_rows(
    root: Path, split: str, context: int, device: torch.device, extras: tuple[str, ...] = ()
) -> torch.Tensor:
    """A fixed, unaugmented sample so scores are comparable between runs."""
    batches = data.Batches(
        data.load_split(root, split), context, 64, seed=1, augment=False, extras=extras
    )
    return torch.from_numpy(next(batches)).to(device)


def train(
    root: Path,
    out: Path,
    minutes: float = 45,
    batch: int = 16,
    lr: float = 1e-3,
    device: str = "auto",
    seed: int = 0,
    resume: bool = False,
    start_from: Path | None = None,
    **size,
) -> Path:
    where = pick_device(device)
    torch.manual_seed(seed)
    on_gpu = where.type == "cuda"
    extras = tuple(size.get("extras") or ())
    config = ModelConfig(vocab=len(tk.VOCAB) if extras else tk.BASE_SIZE, **size)
    model = ChipClimber(config).to(where)
    if start_from:
        start_weights(model, start_from)
    parameters = sum(p.numel() for p in model.parameters())
    songs = data.load_split(root, "train")
    batches = data.Batches(songs, config.context, batch, seed, extras=extras)
    valid = held_out_rows(root, "valid", config.context, where, extras)
    print(f"{parameters / 1e6:.1f}M parameters on {where}, {len(songs)} songs, {minutes:g} minutes")

    decay = [p for p in model.parameters() if p.dim() > 1]
    rest = [p for p in model.parameters() if p.dim() <= 1]
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=where.type == "cuda")
    needs_scaling = where.type == "cuda" and half_precision() == torch.float16
    scaler = torch.amp.GradScaler(where.type, enabled=needs_scaling)

    best, log, checkpoint = math.inf, [], out / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    start = last = time.time()
    step, running, budget = 0, [], minutes * 60
    snapshot = out / "resume.pt"
    if resume and snapshot.exists():
        saved = torch.load(snapshot, map_location=where, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, best, log = saved["step"], saved["best"], saved["log"]
        start = time.time() - saved["elapsed"]
        batches.rng = np.random.default_rng([seed, step])
        print(f"Resuming at step {step}")
    while True:
        # The schedule follows the clock, so any time budget gets a full warmup and cooldown.
        progress = min(1.0, (time.time() - start) / budget)
        rate = (
            lr * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))
        )
        for group in optimizer.param_groups:
            group["lr"] = rate
        rows = torch.from_numpy(next(batches)).to(where)
        loss = loss_of(model, rows)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        running.append(loss.detach())
        step += 1
        if step % 200 == 0 or progress >= 1:
            score = validate(model, valid)
            mean = torch.stack(running).mean().item()
            now = time.time()
            speed = len(running) * batch * config.context / (now - last)
            entry = {
                "step": step,
                "minutes": round((now - start) / 60, 2),
                "train": round(mean, 4),
                "valid": round(score, 4),
                "tokens_per_second": round(speed),
                "gpu_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1) if on_gpu else 0,
            }
            log.append(entry)
            marker = ""
            if score < best:
                best, marker = score, "  *"
                save(model, checkpoint, step=step, valid=score)
            print(
                f"{entry['minutes']:6.1f} min  step {step:6d}  train {mean:.3f}  "
                f"valid {score:.3f}  {speed / 1e3:.0f}k tok/s{marker}",
                flush=True,
            )
            (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
            state |= {"best": best, "log": log, "elapsed": now - start}
            torch.save(state, snapshot.with_suffix(".part"))
            snapshot.with_suffix(".part").replace(snapshot)
            running, last = [], time.time()
        if progress >= 1:
            print(f"Best validation loss {best:.4f}, saved to {checkpoint}")
            return checkpoint
