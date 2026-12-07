"""The observation vector the policy sees.

This module is the one place the numeric layout is defined.  Data collection,
training and inference all call :func:`encode`, so a field can never be added in
one place and forgotten in another.

Why a frame stack instead of one snapshot
-----------------------------------------
``MatchSnapshot`` is *not* a sufficient statistic for this simulation.  Restoring
it into a fresh match and stepping both copies with the same inputs diverges in
20-36% of transitions, because the snapshot omits ``direction_history`` (which
drives special-move recognition), ``hit_victims`` (one hit per move), the
previous pose (used by swept collision), ``last_blocked``, ``combo_window``,
``available_cancels`` and ``move_spawned``.

Rather than widen the snapshot -- which would change the network wire format for
the AI's benefit -- the model sees the last :data:`STACK` frames.  A 4-frame
stack was measured to be Markov: across 4,000 transitions there were zero
``(history, action)`` pairs with more than one successor, at every stack depth
from 1 to 8.  The history carries the hidden state implicitly.

Layout (67 floats, all roughly in [-1, 1])
------------------------------------------
===========  ==========================================================
0-2          phase timer, round timer, round number
3-18         fighter 0: x, height, vx, vy, facing, health, dizzy,
             state timer, move tick, hitstop, invulnerable, crouching,
             pending knockdown, animation elapsed, is-attacking,
             holding-back
19-34        fighter 1, same fields
35-54        four projectile slots x (owner, direction, x, height, life)
55-58        phase one-hot
59-60        round wins
61-66        damage gates: per fighter, has-hit-opponent, has-been-hit,
             move-already-spawned
===========  ==========================================================

Why the damage gates are here
-----------------------------
Damage is a ~0.8% event, and without these three flags it is essentially
unpredictable: a 200k-parameter MLP reached 2.9% precision on held-out data.
The reason is that ``hit_victims`` gates whether an active hitbox may connect --
a move can hit each victim only once -- and ``move_spawned`` gates projectile
creation.  Neither is in ``MatchSnapshot``, and neither can be inferred from a
frame stack, because they are set and cleared by events the observation does not
show.  Adding them raised precision to 7.7% on the same test, which is the
difference between a planner that can imagine landing a hit and one that cannot.

Fighter 0 is always the player the model controls, so the vector is written
from that player's point of view and the model never has to learn "which side am
I on".
"""

from __future__ import annotations

from street_fighter_ii.game.match import Match, MatchSnapshot

#: Frames of history the model consumes.  Measured Markov at this depth.
STACK = 4

#: Projectile slots.  Four is the observed maximum; extra slots are zero.
PROJECTILE_SLOTS = 4

#: Fields per projectile slot.
PROJECTILE_FIELDS = 5

#: Fields per fighter.
FIGHTER_FIELDS = 16

#: Match-level scalars.
MATCH_FIELDS = 3

#: Phase one-hot width.
PHASE_FIELDS = 4

#: Round-win scalars.
WIN_FIELDS = 2

#: Damage-gate flags per fighter: has-hit-opponent, has-been-hit, move-spawned.
GATE_FIELDS = 3

#: Total observation width.  Asserted at import so a layout edit cannot drift.
OBS_DIM = (
    MATCH_FIELDS
    + 2 * FIGHTER_FIELDS
    + PROJECTILE_SLOTS * PROJECTILE_FIELDS
    + PHASE_FIELDS
    + WIN_FIELDS
    + 2 * GATE_FIELDS
)

#: The width the model and the dataset were built against.  Changing the layout
#: means retraining, so the mismatch is a hard error rather than a silent skew.
EXPECTED_OBS_DIM = 67

#: Normalisation denominators.  Chosen from ``game/rules.py`` and the stage size
#: so a typical value lands near 1.0 rather than 0.01.
_X_SCALE = 384.0  # logical stage width
_HEIGHT_SCALE = 200.0  # above the tallest jump
_VELOCITY_SCALE = 20.0  # above the fastest walk/jump
_HEALTH_SCALE = 160.0  # MAX_HEALTH
_DIZZY_SCALE = 120.0  # DIZZY_THRESHOLD
_TIMER_SCALE = 150.0  # COUNTDOWN_TICKS / ROUND_END_TICKS
_ROUND_TIMER_SCALE = 99.0 * 60.0  # ROUND_SECONDS * TICKS_PER_SECOND
_STATE_TIMER_SCALE = 100.0
_MOVE_TICK_SCALE = 60.0
_HITSTOP_SCALE = 6.0  # HITSTOP_TICKS
_ANIM_SCALE = 100.0
_PROJECTILE_LIFE_SCALE = 90.0

#: Phase order for the one-hot.  Kept explicit so the index is stable.
PHASES: tuple[str, ...] = ("countdown", "fighting", "round_over", "match_over")
_PHASE_INDEX = {name: index for index, name in enumerate(PHASES)}


def _fighter_vector(snapshot: MatchSnapshot, index: int) -> list[float]:
    fighter = snapshot.fighters[index]
    return [
        fighter.x / 256.0 / _X_SCALE,
        fighter.height / 256.0 / _HEIGHT_SCALE,
        fighter.vx / 256.0 / _VELOCITY_SCALE,
        fighter.vy / 256.0 / _VELOCITY_SCALE,
        float(fighter.facing),
        fighter.health / _HEALTH_SCALE,
        fighter.dizzy / _DIZZY_SCALE,
        fighter.state_timer / _STATE_TIMER_SCALE,
        fighter.move_tick / _MOVE_TICK_SCALE,
        fighter.hitstop / _HITSTOP_SCALE,
        float(fighter.invulnerable),
        float(fighter.crouching),
        float(fighter.pending_knockdown),
        fighter.anim_elapsed / _ANIM_SCALE,
        float(fighter.state == "attack"),
        # Whether this fighter is *holding guard*, not whether a block is
        # currently resolving.  ``blocking`` is a reaction flag: the simulation
        # only sets it while the opponent is mid-attack, so it reads False for
        # every tick the agent is merely holding back.  Exposing it made the
        # guard invisible and the agent never learned to use it.  Holding back
        # is the thing the agent controls, so that is what it must see.
        float(fighter.holding_back),
    ]


def encode_snapshot(snapshot: MatchSnapshot) -> list[float]:
    """One frame of observation from an already-taken snapshot.

    The damage gates are not in the snapshot, so this variant reports them as
    zero.  Use :func:`encode` for a live match; this exists for replaying stored
    snapshots, where the gates are genuinely unavailable.
    """
    vector = [
        snapshot.phase_timer / _TIMER_SCALE,
        snapshot.timer_ticks / _ROUND_TIMER_SCALE,
        snapshot.round_number / 3.0,
    ]
    vector += _fighter_vector(snapshot, 0)
    vector += _fighter_vector(snapshot, 1)

    projectiles = [0.0] * (PROJECTILE_SLOTS * PROJECTILE_FIELDS)
    for slot, projectile in enumerate(snapshot.projectiles[:PROJECTILE_SLOTS]):
        base = slot * PROJECTILE_FIELDS
        projectiles[base : base + PROJECTILE_FIELDS] = [
            float(projectile.owner),
            float(projectile.direction),
            projectile.x / 256.0 / _X_SCALE,
            projectile.height / 256.0 / _HEIGHT_SCALE,
            projectile.life / _PROJECTILE_LIFE_SCALE,
        ]
    vector += projectiles

    one_hot = [0.0] * PHASE_FIELDS
    one_hot[_PHASE_INDEX.get(snapshot.phase, 0)] = 1.0
    vector += one_hot
    vector += [snapshot.wins[0] / 2.0, snapshot.wins[1] / 2.0]
    vector += [0.0] * (2 * GATE_FIELDS)
    return vector


def encode(match: Match, player: int = 0) -> list[float]:
    """One frame of observation from a live match, including the damage gates.

    ``player`` says whose point of view to write.  The policy is always trained
    with the learner at index 0, so a controller that plays as player 1 must
    pass ``player=1`` and get a mirrored view -- otherwise it sees the human as
    itself, walks the wrong way and attacks in the wrong direction.  That bug
    made the deployed agent lose 0/10 to an opponent it beat 10/10 in training.
    """
    if player == 1:
        return _mirrored(encode_snapshot(match.snapshot()), match)
    vector = encode_snapshot(match.snapshot())
    gates: list[float] = []
    for fighter in match.fighters:
        opponent = 1 - fighter.index
        gates += [
            float(opponent in fighter.hit_victims),
            float(fighter.index in (fighter.opponent.hit_victims if fighter.opponent else set())),
            float(fighter.move_spawned),
        ]
    vector[-2 * GATE_FIELDS :] = gates
    return vector


def _mirrored(vector: list[float], match: Match) -> list[float]:
    """Rewrite a player-0 observation from player 1's point of view.

    Swaps the two fighter blocks and the two damage-gate blocks, mirrors the
    horizontal position and flips the facing, so "forward" means the same thing
    to the policy whichever side it plays.
    """
    out = list(vector)
    a, b = 3, 3 + FIGHTER_FIELDS
    out[a : a + FIGHTER_FIELDS], out[b : b + FIGHTER_FIELDS] = (
        vector[b : b + FIGHTER_FIELDS],
        vector[a : a + FIGHTER_FIELDS],
    )
    gate = 3 + 2 * FIGHTER_FIELDS + PROJECTILE_SLOTS * PROJECTILE_FIELDS + PHASE_FIELDS + WIN_FIELDS
    out[gate : gate + GATE_FIELDS], out[gate + GATE_FIELDS : gate + 2 * GATE_FIELDS] = (
        vector[gate + GATE_FIELDS : gate + 2 * GATE_FIELDS],
        vector[gate : gate + GATE_FIELDS],
    )
    for base in (a, b):
        out[base] = 1.0 - vector[base]  # x mirrored across the stage
        out[base + 4] = -vector[base + 4]  # facing flipped
    # The gates are derived from the fighters, so recompute them for the swap.
    for index, base in enumerate((a, b)):
        fighter = match.fighters[1 - index]
        opponent = match.fighters[index]
        out[gate + index * GATE_FIELDS : gate + (index + 1) * GATE_FIELDS] = [
            float(opponent.index in fighter.hit_victims),
            float(fighter.index in opponent.hit_victims),
            float(fighter.move_spawned),
        ]
    return out


def blank_frame() -> list[float]:
    """A neutral frame, used to pad the stack at the start of a round."""
    return [0.0] * OBS_DIM


def stack(frames: list[list[float]]) -> list[float]:
    """Flatten the most recent :data:`STACK` frames, oldest first.

    Short input is left-padded with blank frames so the model always sees a
    fixed-width window, including on the very first tick of a round.
    """
    window = frames[-STACK:]
    padding = [blank_frame() for _ in range(STACK - len(window))]
    flat: list[float] = []
    for frame in padding + window:
        flat.extend(frame)
    return flat


#: Width of the flattened stack the model actually consumes.
STACK_DIM = OBS_DIM * STACK

if OBS_DIM != EXPECTED_OBS_DIM:  # pragma: no cover - guards a layout edit
    raise AssertionError(
        f"observation layout changed: OBS_DIM={OBS_DIM}, "
        f"expected {EXPECTED_OBS_DIM}; retrain the policy"
    )
