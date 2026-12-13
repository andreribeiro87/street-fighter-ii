"""Plot the training histories written by the two trainers.

Both trainers append one record per iteration to a ``.json`` next to the
checkpoint, so the curves can be redrawn at any time without retraining.

Usage::

    python tools/plot_training.py
    python tools/plot_training.py --out docs/images
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt

#: One colour per series, kept consistent across both figures.
COLOURS = {
    "win_rate": "#2f7ed8",
    "hard_win_rate": "#d62728",
    "entropy": "#2ca02c",
    "loss": "#9467bd",
    "aux": "#ff7f0e",
}


def load(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"no training history at {path}")
    return json.loads(path.read_text()).get("history", [])


def smooth(values: list[float], window: int = 10) -> list[float]:
    """Moving average, so a noisy per-iteration curve stays readable."""
    if window <= 1 or len(values) < window:
        return values
    out = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start : index + 1]
        out.append(sum(chunk) / len(chunk))
    return out


#: Panels drawn for every history file, as (key, title, ylabel).  A key that is
#: missing from a history is skipped, so one renderer serves both trainers.
PANELS: tuple[tuple[str, str, str], ...] = (
    ("win_rate", "Overall win rate", "%"),
    ("hard_win_rate", "Worst-archetype win rate", "%"),
    ("entropy", "Policy entropy", "nats"),
    ("mean_loss", "PPO loss", ""),
    ("loss", "PPO loss", ""),
    ("actor_loss", "Actor loss", ""),
    ("critic_loss", "Critic loss", ""),
    ("approx_kl", "Approx KL", ""),
    ("clip_fraction", "Clip fraction", ""),
    ("explained_variance", "Explained variance", ""),
    ("ratio", "Mean importance ratio", ""),
    ("reward_mean", "Mean episode reward", ""),
    ("reward_std", "Episode reward std", ""),
    ("episode_length", "Episode length", "ticks"),
    ("aux", "Auxiliary state loss", ""),
    ("steps", "Steps per iteration", ""),
)


def plot_history(history: list[dict], title: str, out: Path, name: str) -> Path:
    """Draw every metric present in ``history`` as its own panel."""
    available = [(key, label, unit) for key, label, unit in PANELS if key in history[0]]
    # Per-archetype win rates are recorded as ``win_<kind>``.
    archetypes = sorted(
        key for key in history[0] if key.startswith("win_")
    )
    available += [(key, key[4:] + " win rate", "%") for key in archetypes]

    columns = 3
    rows = (len(available) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(13, 3.1 * rows))
    figure.suptitle(title, fontsize=13, y=0.995)
    flat = list(axes.flatten()) if rows > 1 else list(axes)

    iterations = [row["iteration"] for row in history]
    for axis, (key, label, unit) in zip(flat, available):
        values = [row.get(key, 0.0) for row in history]
        percent = unit == "%"
        scale = 100.0 if percent else 1.0
        axis.plot(iterations, [v * scale for v in values], alpha=0.3, linewidth=0.8)
        axis.plot(iterations, [v * scale for v in smooth(values)], linewidth=2)
        axis.set_title(label, fontsize=9)
        axis.set_xlabel("iteration", fontsize=8)
        if unit:
            axis.set_ylabel(unit, fontsize=8)
        if key == "entropy":
            import math

            from street_fighter_ii.ai.actions import N_ACTIONS

            axis.axhline(math.log(N_ACTIONS), color="grey", linestyle="--",
                         linewidth=1, label="uniform")
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.3)

    for axis in flat[len(available):]:
        axis.axis("off")

    figure.tight_layout()
    path = out / name
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", default="docs/images")
    args = parser.parse_args()

    models = Path(args.models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    written = []
    state = load(models / "policy.json")
    if state:
        written.append(
            plot_history(state, "State policy -- PPO self-play", out,
                         "training-state-policy.png")
        )
    pixel = load(models / "pixel-policy.json")
    if pixel:
        written.append(
            plot_history(pixel, "Pixel policy -- PPO self-play", out,
                         "training-pixel-policy.png")
        )

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
