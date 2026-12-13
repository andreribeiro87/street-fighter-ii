"""The parts the two PPO trainers share.

The state trainer and the pixel trainer differ in what the policy eats and how a
batch is converted, but the optimisation loop, the metric record and the
checkpoint format were duplicated between them -- 118 identical lines out of
601.  This module holds the shared middle; each tool keeps its own collection
and policy setup.
"""

from __future__ import annotations

from pathlib import Path

import torch


def ppo_epochs(
    epochs: int,
    samples: int,
    minibatch: int,
    step,
    device: torch.device,
) -> list[dict]:
    """Run ``epochs`` passes of minibatch updates.

    ``step`` is called with a batch of indices and must return the loss
    dictionary from ``ppo_losses``.  Passing the update as a callable keeps this
    function free of any knowledge of the policy's input layout -- the pixel
    trainer converts ``uint8`` frames inside its closure, the state trainer does
    not convert at all.
    """
    records: list[dict] = []
    for _ in range(epochs):
        permutation = torch.randperm(samples, device=device)
        for start in range(0, samples - minibatch + 1, minibatch):
            records.append(step(permutation[start : start + minibatch]))
    return records


def average(records: list[dict], key: str) -> float:
    """Mean of one key across minibatch records."""
    values = [record.get(key, 0.0) for record in records]
    return sum(values) / max(len(values), 1)


def save_checkpoint(
    path: Path,
    *,
    config: dict,
    state_dict: dict,
    iteration: int,
    metrics: dict,
) -> None:
    """Write a checkpoint in the format both trainers use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config,
            "state_dict": state_dict,
            "iteration": iteration,
            **metrics,
        },
        path,
    )
