"""Learned world model and planning for the CPU opponent.

The package is optional: nothing in ``game/``, ``core/`` or ``network/`` imports
it, and the game runs exactly as before without torch installed.  Only the
``--mode model`` path and the ``tools/`` scripts touch it.

``observation`` and ``actions`` are pure-Python and importable without torch, so
data collection and the tests do not need the deep-learning stack.
"""

from __future__ import annotations

from street_fighter_ii.ai.actions import (
    ACTION_REPEAT,
    N_ACTIONS,
    action_name,
    is_canonical,
    legal_actions,
    mirror_mask,
    to_action,
    to_frame,
    to_mask,
)
from street_fighter_ii.ai.observation import (
    OBS_DIM,
    STACK,
    STACK_DIM,
    blank_frame,
    encode,
    encode_snapshot,
    stack,
)

__all__ = [
    "ACTION_REPEAT",
    "N_ACTIONS",
    "OBS_DIM",
    "STACK",
    "STACK_DIM",
    "action_name",
    "blank_frame",
    "encode",
    "encode_snapshot",
    "is_canonical",
    "legal_actions",
    "mirror_mask",
    "stack",
    "to_action",
    "to_frame",
    "to_mask",
]
