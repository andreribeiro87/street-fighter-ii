"""The action space the policy chooses from.

A controller emits a 10-bit :class:`InputFrame` mask, but only 576 of those are
legal and the CPU only ever uses 28.  Predicting over 576 near-duplicate actions
wastes capacity and data, so the policy works on a coarse space.

Why 16 and not 576
-----------------
The first version used 63 actions (9 directions x 7 button states).  Measured on
2.2M transitions, the damage rate of every one of those actions was between 0.5%
and 1.5% -- the action barely predicts whether a hit lands, because whether a
hit lands depends on range, timing and the opponent's state far more than on
which button was pressed.  With 63 near-equivalent choices the policy gradient
is mostly noise, and the trained agent locked onto a single action
(``right+hk`` 83% of ticks) and stalled.

The 16 actions below are the ones that actually differ in outcome: movement,
the two defensive options, the unblockable throw, the jump-in that beats
blocking, and the fast normals.  Everything else was a slower or worse version
of one of these.

Sixteen is not a magic number -- it is what survived: nine were added after the
63-action version stalled, and one (``jump-forward+hk``) was added after the
15-action version could not beat a blocking opponent, because ``UP|HK`` alone
jumps straight up and lands nothing.
"""

from __future__ import annotations

from street_fighter_ii.core.input import Button, InputFrame

#: (name, mask) in a fixed order.  The index is the action id.
ACTIONS: tuple[tuple[str, int], ...] = (
    ("neutral", 0),
    ("forward", int(Button.RIGHT)),
    ("back", int(Button.LEFT)),
    ("crouch", int(Button.DOWN)),
    ("forward+lp", int(Button.RIGHT | Button.LP)),
    ("forward+hp", int(Button.RIGHT | Button.HP)),
    ("forward+mk", int(Button.RIGHT | Button.MK)),
    ("crouch+hp", int(Button.DOWN | Button.HP)),
    ("crouch+lk", int(Button.DOWN | Button.LK)),
    ("jump-forward", int(Button.UP | Button.RIGHT)),
    # A jump-in needs both the horizontal and the attack: UP|HK alone jumps
    # straight up and lands nothing, which is why the first version of this
    # table could not beat a blocking opponent at all.
    ("jump-forward+hk", int(Button.UP | Button.RIGHT | Button.HK)),
    ("jump-forward+mk", int(Button.UP | Button.RIGHT | Button.MK)),
    ("jump+hk", int(Button.UP | Button.HK)),
    ("back+hp", int(Button.LEFT | Button.HP)),
    ("back+lk", int(Button.LEFT | Button.LK)),
    ("down-forward+hp", int(Button.DOWN | Button.RIGHT | Button.HP)),
    # The dedicated fireball key (F/H).  A fast 6-damage projectile with a
    # 9-frame startup, added to the game after this table was first written;
    # without it the agent could not use the move at all.
    ("fireball", int(Button.FIREBALL)),
)

#: Number of discrete actions.
N_ACTIONS = len(ACTIONS)

#: Ticks each policy decision is held before sampling a new one (~15 decisions
#: per second at 60fps).  Sampling every tick made the deployed agent flicker
#: directions 71-87% of ticks and restart its walk animation constantly; a
#: human holds a direction for several ticks at a time.
ACTION_REPEAT = 4

_LEFT_RIGHT = int(Button.LEFT) | int(Button.RIGHT)


def mirror_mask(mask: int) -> int:
    """Swap LEFT/RIGHT bits: express a facing-relative mask as an absolute one.

    The observation is written from the learner's point of view (``forward``
    always means "towards the opponent"), but ``ACTIONS`` masks are absolute
    (RIGHT = screen-right).  Applying them unmirrored as player 1 inverts
    every direction while leaving directionless actions (fireball) untouched
    -- exactly the split that let spam dominate.  Mirror before sending when
    the learner sits in seat 1.
    """
    if mask & _LEFT_RIGHT == _LEFT_RIGHT:
        return mask  # both held: sanitize_mask cancels them anyway
    mirrored = mask & ~_LEFT_RIGHT
    if mask & int(Button.LEFT):
        mirrored |= int(Button.RIGHT)
    if mask & int(Button.RIGHT):
        mirrored |= int(Button.LEFT)
    return mirrored

_NAMES = tuple(name for name, _ in ACTIONS)
_MASKS = tuple(mask for _, mask in ACTIONS)


def to_frame(action: int) -> InputFrame:
    """Ready-to-send input frame for an action index."""
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"action {action} outside 0..{N_ACTIONS - 1}")
    return InputFrame(_MASKS[action])


def to_mask(action: int) -> int:
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"action {action} outside 0..{N_ACTIONS - 1}")
    return _MASKS[action]


def action_name(action: int) -> str:
    return _NAMES[action]


def legal_actions() -> tuple[int, ...]:
    return tuple(range(N_ACTIONS))


def to_action(mask: int) -> int:
    """Nearest action index for a raw mask.

    The policy never needs this, but the evaluator and the data tools do: they
    record raw masks and must map them onto the reduced space.  An exact match
    wins; otherwise the closest action by Hamming distance is used, which keeps
    the mapping total without inventing a second table.
    """
    if mask in _MASKS:
        return _MASKS.index(mask)
    best, best_distance = 0, 1 << 30
    for index, candidate in enumerate(_MASKS):
        distance = (mask ^ candidate).bit_count()
        if distance < best_distance:
            best, best_distance = index, distance
    return best


def is_canonical(mask: int) -> bool:
    """True when ``mask`` is exactly one of the actions."""
    return mask in _MASKS
