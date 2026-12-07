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


def plot_policy(history: list[dict], out: Path) -> Path:
    """Win rate, worst-archetype win rate, entropy and loss for the state policy."""
    iterations = [row["iteration"] for row in history]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    figure.suptitle("State policy — PPO self-play (400 iterations)", fontsize=13)

    ax = axes[0][0]
    ax.plot(iterations, [r["win_rate"] * 100 for r in history],
            color=COLOURS["win_rate"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, [v * 100 for v in smooth([r["win_rate"] for r in history])],
            color=COLOURS["win_rate"], linewidth=2, label="overall")
    ax.plot(iterations, [r["hard_win_rate"] * 100 for r in history],
            color=COLOURS["hard_win_rate"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, [v * 100 for v in smooth([r["hard_win_rate"] for r in history])],
            color=COLOURS["hard_win_rate"], linewidth=2, label="worst archetype")
    ax.set_title("Win rate")
    ax.set_ylabel("%")
    ax.set_ylim(-2, 102)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(iterations, [r["entropy"] for r in history],
            color=COLOURS["entropy"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, smooth([r["entropy"] for r in history]),
            color=COLOURS["entropy"], linewidth=2)
    ax.axhline(2.7726, color="grey", linestyle="--", linewidth=1,
               label="uniform (ln 16)")
    ax.set_title("Policy entropy")
    ax.set_ylabel("nats")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(iterations, [r["mean_loss"] for r in history],
            color=COLOURS["loss"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, smooth([r["mean_loss"] for r in history]),
            color=COLOURS["loss"], linewidth=2)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title("PPO loss")
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(iterations, [r["steps"] for r in history],
            color="#7f7f7f", alpha=0.5, linewidth=0.8)
    ax.plot(iterations, smooth([r["steps"] for r in history], 20),
            color="#7f7f7f", linewidth=2)
    ax.set_title("Steps per iteration")
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)

    figure.tight_layout()
    path = out / "training-state-policy.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def plot_pixel(history: list[dict], out: Path) -> Path:
    """Win rate, entropy, loss and the auxiliary state-prediction loss."""
    iterations = [row["iteration"] for row in history]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    figure.suptitle("Pixel policy — PPO self-play (150 iterations)", fontsize=13)

    ax = axes[0][0]
    ax.plot(iterations, [r["win_rate"] * 100 for r in history],
            color=COLOURS["win_rate"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, [v * 100 for v in smooth([r["win_rate"] for r in history])],
            color=COLOURS["win_rate"], linewidth=2, label="overall")
    ax.plot(iterations, [r["hard_win_rate"] * 100 for r in history],
            color=COLOURS["hard_win_rate"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, [v * 100 for v in smooth([r["hard_win_rate"] for r in history])],
            color=COLOURS["hard_win_rate"], linewidth=2, label="worst archetype")
    ax.set_title("Win rate")
    ax.set_ylabel("%")
    ax.set_ylim(-2, 102)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(iterations, [r["entropy"] for r in history],
            color=COLOURS["entropy"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, smooth([r["entropy"] for r in history]),
            color=COLOURS["entropy"], linewidth=2)
    ax.axhline(2.7726, color="grey", linestyle="--", linewidth=1,
               label="uniform (ln 16)")
    ax.set_title("Policy entropy")
    ax.set_ylabel("nats")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(iterations, [r["loss"] for r in history],
            color=COLOURS["loss"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, smooth([r["loss"] for r in history]),
            color=COLOURS["loss"], linewidth=2)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title("PPO loss")
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(iterations, [r["aux"] for r in history],
            color=COLOURS["aux"], alpha=0.3, linewidth=0.8)
    ax.plot(iterations, smooth([r["aux"] for r in history]),
            color=COLOURS["aux"], linewidth=2)
    ax.set_title("Auxiliary state-prediction loss")
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)

    figure.tight_layout()
    path = out / "training-pixel-policy.png"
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
        written.append(plot_policy(state, out))
    pixel = load(models / "pixel-policy.json")
    if pixel:
        written.append(plot_pixel(pixel, out))

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
