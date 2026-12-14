"""Move definitions.

Moves live in code rather than JSON because they are gameplay design, not
extracted asset data: they reference animations by name, own their hit geometry
and are shared immutably between both fighters (Flyweight).  Per-character
differences are small numeric overrides.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TypedDict, Unpack

from street_fighter_ii.collision.geometry import Point
from street_fighter_ii.core.input import Button
from street_fighter_ii.game.rules import BLOCK_CHIP_DAMAGE, HITSTOP_TICKS, THROW_DAMAGE

PUNCH_ANY = Button.LP | Button.MP | Button.HP
KICK_ANY = Button.LK | Button.MK | Button.HK

#: Local hit/hurt coordinates use "origin at the feet, +x forward, +y up".
LocalShape = tuple[Point, ...]

PUSH_HALF = 20
THROW_RANGE = 40


@dataclass(frozen=True, slots=True)
class ProjectileSpec:
    speed: int = 4
    damage: int = 14
    hitstun: int = 18
    blockstun: int = 8
    lifetime: int = 90
    half_width: int = 13
    half_height: int = 10


@dataclass(frozen=True, slots=True)
class Move:
    id: str
    animation: str
    stance: str  # "stand", "crouch" or "air"
    button: Button
    startup: int
    active: int
    recovery: int
    damage: int
    hitstun: int
    blockstun: int
    hitstop: int = HITSTOP_TICKS
    pushback: int = 3
    launch_x: int = 0
    launch_y: int = 0
    knockdown: bool = False
    runback: str = "closest"
    unblockable: bool = False
    travel_x: int = 0  # per-tick forward drift while active
    chip: int = 0
    hitboxes: tuple[LocalShape, ...] = field(default_factory=tuple)
    projectile: ProjectileSpec | None = None
    cancel_into: tuple[str, ...] = ()
    priority: int = 0
    strength: str = "light"

    @property
    def duration(self) -> int:
        return self.startup + self.active + self.recovery

    def phase_at(self, tick: int) -> str:
        if tick < self.startup:
            return "startup"
        if tick < self.startup + self.active:
            return "active"
        return "recovery"


def _box(x0: float, y0: float, x1: float, y1: float) -> LocalShape:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _torso(height: float) -> tuple[LocalShape, ...]:
    """Two convex pieces: chest and legs (decomposition of a tall body)."""
    return (
        ((-19, height * 0.42), (16, height * 0.42), (20, height), (-16, height)),
        ((-17, 0), (17, 0), (18, height * 0.46), (-18, height * 0.46)),
    )


def _crouch_torso() -> tuple[LocalShape, ...]:
    return (
        ((-20, 24), (18, 24), (22, 62), (-18, 62)),
        ((-18, 0), (18, 0), (18, 28), (-18, 28)),
    )


class _MoveExtras(TypedDict, total=False):
    """Optional :class:`Move` overrides accepted by :func:`_normal`."""

    hitstop: int
    pushback: int
    launch_y: int
    knockdown: bool
    unblockable: bool
    travel_x: int
    chip: int
    projectile: ProjectileSpec | None
    cancel_into: tuple[str, ...]
    priority: int
    strength: str


def _normal(
    move_id: str,
    stance: str,
    button: Button,
    startup: int,
    active: int,
    recovery: int,
    damage: int,
    hitstun: int,
    blockstun: int,
    hitbox: LocalShape,
    **kwargs: Unpack[_MoveExtras],
) -> Move:
    return Move(
        id=move_id,
        animation=move_id,
        stance=stance,
        button=button,
        startup=startup,
        active=active,
        recovery=recovery,
        damage=damage,
        hitstun=hitstun,
        blockstun=blockstun,
        hitboxes=(hitbox,),
        **kwargs,
    )


def build_moves(character: str) -> dict[str, Move]:
    """Return the shared move table plus character overrides."""
    moves: dict[str, Move] = {}
    add = moves.__setitem__

    # -- standing normals ----------------------------------------------------
    add(
        "stand_lp",
        _normal(
            "stand_lp",
            "stand",
            Button.LP,
            4,
            3,
            7,
            6,
            12,
            8,
            _box(16, 60, 46, 80),
            priority=1,
            cancel_into=("stand_mp", "stand_hp", "hadouken"),
        ),
    )
    add(
        "stand_mp",
        _normal(
            "stand_mp",
            "stand",
            Button.MP,
            6,
            3,
            10,
            11,
            15,
            10,
            _box(18, 56, 52, 82),
            priority=2,
            strength="medium",
            cancel_into=("stand_hp", "hadouken", "shoryuken"),
        ),
    )
    add(
        "stand_hp",
        _normal(
            "stand_hp",
            "stand",
            Button.HP,
            9,
            4,
            15,
            16,
            19,
            12,
            _box(20, 72, 58, 96),
            priority=3,
            pushback=5,
            strength="heavy",
        ),
    )
    add(
        "stand_lk",
        _normal(
            "stand_lk",
            "stand",
            Button.LK,
            5,
            3,
            9,
            8,
            13,
            8,
            _box(16, 28, 50, 56),
            priority=2,
            cancel_into=("tatsumaki",),
        ),
    )
    add(
        "stand_mk",
        _normal(
            "stand_mk",
            "stand",
            Button.MK,
            8,
            4,
            13,
            14,
            17,
            11,
            _box(18, 56, 60, 84),
            priority=3,
            strength="medium",
        ),
    )
    add(
        "stand_hk",
        _normal(
            "stand_hk",
            "stand",
            Button.HK,
            12,
            4,
            18,
            19,
            21,
            13,
            _box(20, 62, 66, 96),
            priority=4,
            pushback=6,
            strength="heavy",
        ),
    )

    # -- crouching normals ---------------------------------------------------
    add(
        "crouch_lp",
        _normal(
            "crouch_lp",
            "crouch",
            Button.LP,
            3,
            3,
            8,
            5,
            11,
            7,
            _box(14, 30, 42, 52),
            priority=1,
        ),
    )
    add(
        "crouch_mp",
        _normal(
            "crouch_mp",
            "crouch",
            Button.MP,
            5,
            3,
            11,
            10,
            14,
            9,
            _box(16, 22, 48, 54),
            priority=2,
            strength="medium",
        ),
    )
    add(
        "crouch_hp",
        _normal(
            "crouch_hp",
            "crouch",
            Button.HP,
            7,
            4,
            14,
            15,
            17,
            11,
            _box(18, 18, 52, 58),
            priority=3,
            strength="heavy",
        ),
    )
    add(
        "crouch_lk",
        _normal(
            "crouch_lk",
            "crouch",
            Button.LK,
            4,
            3,
            9,
            6,
            12,
            7,
            _box(14, 4, 44, 32),
            priority=2,
        ),
    )
    add(
        "crouch_mk",
        _normal(
            "crouch_mk",
            "crouch",
            Button.MK,
            7,
            4,
            14,
            12,
            16,
            10,
            _box(16, 2, 54, 38),
            priority=3,
            strength="medium",
            cancel_into=("tatsumaki",),
        ),
    )
    add(
        "crouch_hk",
        _normal(
            "crouch_hk",
            "crouch",
            Button.HK,
            9,
            4,
            20,
            17,
            22,
            12,
            _box(18, 0, 62, 26),
            priority=4,
            strength="heavy",
            knockdown=True,
        ),
    )

    # -- airborne normals (performed while jumping) --------------------------
    add(
        "jump_lp",
        _normal(
            "jump_lp",
            "air",
            Button.LP,
            3,
            10,
            12,
            9,
            14,
            8,
            _box(8, 40, 40, 60),
            priority=2,
        ),
    )
    add(
        "jump_mk",
        _normal(
            "jump_mk",
            "air",
            Button.MK,
            4,
            12,
            14,
            13,
            16,
            10,
            _box(6, 16, 44, 52),
            priority=3,
            strength="medium",
        ),
    )
    add(
        "jump_hk",
        _normal(
            "jump_hk",
            "air",
            Button.HK,
            5,
            14,
            16,
            18,
            20,
            12,
            _box(4, 6, 50, 48),
            priority=4,
            strength="heavy",
        ),
    )

    # -- specials ------------------------------------------------------------
    add(
        "hadouken",
        Move(
            id="hadouken",
            animation="hadouken",
            stance="stand",
            button=PUNCH_ANY,
            startup=11,
            active=2,
            recovery=22,
            damage=13,
            hitstun=18,
            blockstun=10,
            chip=BLOCK_CHIP_DAMAGE,
            projectile=ProjectileSpec(),
            priority=5,
            strength="heavy",
        ),
    )
    # Dedicated fireball key (F/H): a tiny, very fast fireball.  Its size and
    # speed are deliberate — a discrete end-of-tick check steps over a body
    # between two frames, so the hit relies on the swept SAT in collision/ccd.py.
    add(
        "mini_hadouken",
        Move(
            id="mini_hadouken",
            animation="hadouken",
            stance="stand",
            button=Button.FIREBALL,
            startup=9,
            active=2,
            recovery=20,
            damage=6,
            hitstun=12,
            blockstun=8,
            chip=1,
            pushback=2,
            projectile=ProjectileSpec(
                speed=48,
                damage=6,
                hitstun=12,
                blockstun=8,
                lifetime=10,
                half_width=2,
                half_height=2,
            ),
            priority=5,
            strength="light",
        ),
    )
    add(
        "shoryuken",
        Move(
            id="shoryuken",
            animation="shoryuken",
            stance="stand",
            button=PUNCH_ANY,
            startup=3,
            active=12,
            recovery=26,
            damage=22,
            hitstun=24,
            blockstun=14,
            hitboxes=(_box(6, 40, 40, 112),),
            knockdown=True,
            launch_y=6,
            priority=6,
            strength="heavy",
        ),
    )
    add(
        "tatsumaki",
        Move(
            id="tatsumaki",
            animation="tatsumaki",
            stance="stand",
            button=KICK_ANY,
            startup=6,
            active=18,
            recovery=16,
            damage=12,
            hitstun=16,
            blockstun=10,
            hitboxes=(_box(8, 24, 48, 76),),
            priority=5,
            strength="medium",
            travel_x=2,
        ),
    )

    # -- throws (unblockable, short range) -----------------------------------
    add(
        "throw_punch",
        Move(
            id="throw_punch",
            animation="stand_mp",
            stance="stand",
            button=PUNCH_ANY,
            startup=2,
            active=2,
            recovery=24,
            damage=THROW_DAMAGE,
            hitstun=32,
            blockstun=0,
            hitboxes=(_box(0, 40, THROW_RANGE, 80),),
            unblockable=True,
            knockdown=True,
            priority=7,
            strength="heavy",
        ),
    )
    add(
        "throw_kick",
        Move(
            id="throw_kick",
            animation="stand_mk",
            stance="stand",
            button=KICK_ANY,
            startup=2,
            active=2,
            recovery=24,
            damage=THROW_DAMAGE,
            hitstun=32,
            blockstun=0,
            hitboxes=(_box(0, 40, THROW_RANGE, 84),),
            unblockable=True,
            knockdown=True,
            priority=7,
            strength="heavy",
        ),
    )

    if character == "ken":
        moves["hadouken"] = replace(
            moves["hadouken"], damage=11, projectile=ProjectileSpec(speed=5, damage=11)
        )
        moves["shoryuken"] = replace(
            moves["shoryuken"], damage=25, launch_y=7, hitstop=7
        )
        moves["tatsumaki"] = replace(moves["tatsumaki"], damage=14)
    else:
        # Ryu's hurricane kick knocks down in one hit.
        moves["tatsumaki"] = replace(moves["tatsumaki"], knockdown=True)

    return moves


# -- collision templates ------------------------------------------------------
STANDING_HURT = _torso(96)
CROUCHING_HURT = _crouch_torso()
AIRBORNE_HURT = _torso(96)
STANDING_PUSH = _box(-PUSH_HALF, 0, PUSH_HALF, 96)
CROUCHING_PUSH = _box(-PUSH_HALF, 0, PUSH_HALF, 64)
AIRBORNE_PUSH = _box(-PUSH_HALF, 0, PUSH_HALF, 96)
