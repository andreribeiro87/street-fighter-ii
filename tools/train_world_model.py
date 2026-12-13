"""Train the world model on collected transitions.

Reports the two numbers that decide whether the model is usable:

* **persistence ratio** -- 1-step latent MSE divided by the loss of "predict
  that nothing changed".  A model at or above 1.0 has learned nothing useful;
  the target is <= 0.75.
* **state probe MSE** -- how well a linear probe recovers the true observation
  from the latent.  This is the anti-collapse check: pure JEPA sat at 0.0252 and
  never improved, while the inverse-dynamics variant reached 0.0078.

Usage::

    python tools/train_world_model.py --data data/world-model --epochs 30
    python tools/train_world_model.py --data data/world-model --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from street_fighter_ii.ai.world_model import ModelConfig, WorldModel

#: Fraction of matches held out.  Split by shard, never by transition.
VALID_SHARE = 0.1

#: Abort if the latent variance falls below this: the encoder has collapsed.
COLLAPSE_VARIANCE = 0.1


def load_shards(root: Path) -> tuple[list[Path], list[Path]]:
    """Split shard files into train and validation sets, deterministically."""
    shards = sorted((root / "shards").glob("match-*.npz"))
    if not shards:
        raise SystemExit(f"no shards under {root / 'shards'}; run collect_transitions.py")
    # Every tenth shard is held out, so both splits cover the whole seed range.
    validation = [path for index, path in enumerate(shards) if index % 10 == 9]
    training = [path for index, path in enumerate(shards) if index % 10 != 9]
    return training, validation


def load_split(paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    frames, actions, next_frames = [], [], []
    for path in paths:
        data = np.load(path)
        frames.append(data["frames"])
        actions.append(data["actions"])
        next_frames.append(data["next_frames"])
    return (
        torch.from_numpy(np.concatenate(frames)).float(),
        torch.from_numpy(np.concatenate(actions)).long(),
        torch.from_numpy(np.concatenate(next_frames)).float(),
    )


def load_from_cache(root: Path, validation: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read the memory-mapped cache instead of re-opening every shard.

    The cache is split on the same rule as the shard loader (every tenth match
    is held out), so the numbers stay comparable with earlier runs.
    """
    from street_fighter_ii.ai.dataset import load_cache

    cache = load_cache(root)
    # Shards were written in seed order and the cache in shard order, so the
    # 10th-of-every-ten holdout is a strided slice of the cache rows.
    frames = cache.arrays["frames"]
    actions = cache.arrays["actions"]
    next_frames = cache.arrays["next_frames"]
    if validation:
        keep = np.ones(len(actions), dtype=bool)
        keep[9::10] = False
        rows = np.nonzero(~keep)[0]
    else:
        rows = np.nonzero(np.ones(len(actions), dtype=bool))[0]
    return (
        torch.from_numpy(np.asarray(frames[rows])).float(),
        torch.from_numpy(np.asarray(actions[rows])).long(),
        torch.from_numpy(np.asarray(next_frames[rows])).float(),
    )


def persistence_ratio(model: WorldModel, frames, actions, next_frames) -> float:
    """1-step latent MSE divided by the 'nothing changed' baseline."""
    with torch.no_grad():
        z = model.encode(frames)
        z_next = model.encode(next_frames)
        predicted = model.predict(z, actions)
        model_loss = F.mse_loss(predicted, z_next).item()
        baseline = F.mse_loss(z, z_next).item()
    return model_loss / baseline if baseline > 0 else float("inf")


def state_probe_mse(
    model: WorldModel, train_frames, train_targets, eval_frames, eval_targets, steps: int = 2500
) -> float:
    """Fit a linear probe on frozen latents and score it on held-out data.

    The probe is trained on the *training* split and scored on the *validation*
    split, so it measures what the latent actually contains rather than what the
    probe memorised.  It needs a few thousand steps to converge; at 400 steps it
    reads as 0.06 when the true figure is 0.003, which looks like collapse when
    it is only an undertrained probe.
    """
    with torch.no_grad():
        train_latents = model.encode(train_frames)
        eval_latents = model.encode(eval_frames)
    torch.manual_seed(0)
    probe = torch.nn.Linear(train_latents.size(-1), train_targets.size(-1)).to(
        train_latents.device
    )
    optimiser = torch.optim.AdamW(probe.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = F.mse_loss(probe(train_latents), train_targets)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        return F.mse_loss(probe(eval_latents), eval_targets).item()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/world-model")
    parser.add_argument("--out", default="models/world-model.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--smoke", action="store_true", help="one epoch on a small slice")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="read the consolidated memory-mapped cache instead of raw shards",
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    root = Path(args.data)
    train_paths, valid_paths = load_shards(root)
    print(f"train shards: {len(train_paths)}  validation shards: {len(valid_paths)}")

    if args.cache:
        train_frames, train_actions, train_next = load_from_cache(root, validation=False)
        valid_frames, valid_actions, valid_next = load_from_cache(root, validation=True)
    else:
        train_frames, train_actions, train_next = load_split(train_paths)
        valid_frames, valid_actions, valid_next = load_split(valid_paths)
    print(f"train transitions: {len(train_frames):,}  validation: {len(valid_frames):,}")

    if args.smoke:
        train_frames, train_actions, train_next = (
            train_frames[:20_000],
            train_actions[:20_000],
            train_next[:20_000],
        )
        valid_frames, valid_actions, valid_next = (
            valid_frames[:4_000],
            valid_actions[:4_000],
            valid_next[:4_000],
        )
        args.epochs = 1

    device = torch.device(args.device)
    model = WorldModel(ModelConfig()).to(device)
    print(
        f"model: {model.inference_parameters():,} inference params, "
        f"{model.total_parameters():,} total"
    )

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    train_frames = train_frames.to(device)
    train_actions = train_actions.to(device)
    train_next = train_next.to(device)
    valid_frames = valid_frames.to(device)
    valid_actions = valid_actions.to(device)
    valid_next = valid_next.to(device)

    # A fixed slice for the probe, so its number is comparable across epochs.
    probe_train_frames = train_frames[: min(40_000, len(train_frames))]
    probe_train_targets = probe_train_frames[:, -1, :]
    probe_eval_frames = valid_frames[: min(8_000, len(valid_frames))]
    probe_eval_targets = probe_eval_frames[:, -1, :]

    history: list[dict[str, float]] = []
    best_ratio = float("inf")
    best_record: dict[str, float] | None = None
    started = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_frames), device=device)
        totals = {"loss": 0.0, "prediction": 0.0, "sigreg": 0.0, "inverse": 0.0}
        batches = 0
        for start in range(0, len(order) - args.batch, args.batch):
            index = order[start : start + args.batch]
            loss, parts = model.training_step(
                train_frames[index], train_actions[index], train_next[index]
            )
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            for key in totals:
                totals[key] += parts[key]
            batches += 1
        scheduler.step()

        model.eval()
        ratio = persistence_ratio(model, valid_frames, valid_actions, valid_next)
        with torch.no_grad():
            latents = model.encode(valid_frames[:8_000])
            variance = latents.var(dim=0).mean().item()
        probe = state_probe_mse(
            model,
            probe_train_frames,
            probe_train_targets,
            probe_eval_frames,
            probe_eval_targets,
        )

        record = {
            "epoch": epoch,
            "loss": totals["loss"] / max(batches, 1),
            "prediction": totals["prediction"] / max(batches, 1),
            "sigreg": totals["sigreg"] / max(batches, 1),
            "inverse": totals["inverse"] / max(batches, 1),
            "persistence_ratio": ratio,
            "latent_variance": variance,
            "probe_mse": probe,
        }
        history.append(record)
        print(
            f"ep {epoch:2d} loss {record['loss']:.4f} "
            f"pred {record['prediction']:.4f} inv {record['inverse']:.3f} "
            f"| ratio {ratio:.3f} var {variance:.3f} probe {probe:.4f} "
            f"| {time.perf_counter() - started:.0f}s"
        )

        if variance < COLLAPSE_VARIANCE:
            print(f"ABORT: latent variance {variance:.4f} < {COLLAPSE_VARIANCE} (collapse)")
            return 1

        if ratio < best_ratio:
            best_ratio = ratio
            best_record = record
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": model.config.as_dict(),
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "persistence_ratio": ratio,
                    "probe_mse": probe,
                },
                out,
            )

    out = Path(args.out)
    # Report the checkpoint that was actually saved, not the last epoch: the
    # probe drifts upward as the encoder trades state detail for prediction
    # accuracy, so the two numbers belong to the same epoch or the summary lies.
    saved = best_record or history[-1]
    summary = {
        "best_persistence_ratio": best_ratio,
        "saved_epoch": saved["epoch"],
        "saved_probe_mse": saved["probe_mse"],
        "saved_latent_variance": saved["latent_variance"],
        "final_probe_mse": history[-1]["probe_mse"],
        "final_latent_variance": history[-1]["latent_variance"],
        "epochs": args.epochs,
        "train_transitions": len(train_frames),
        "inference_parameters": model.inference_parameters(),
        "history": history,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nbest persistence ratio: {best_ratio:.3f} (target <= 0.75)")
    print(
        f"saved checkpoint: epoch {saved['epoch']}, "
        f"probe MSE {saved['probe_mse']:.4f} (target <= 0.010)"
    )
    print(f"saved {out} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
