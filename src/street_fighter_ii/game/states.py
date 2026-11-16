"""Fighter behaviour states.

Each state owns one mode of behaviour and returns the next state name (or
``None`` to stay).  The transition table in :data:`TRANSITIONS` is the single
source of truth for what may follow what, which is why an illegal jump from
knockdown to attack raises instead of silently corrupting the animation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from street_fighter_ii.core.input import Button

if TYPE_CHECKING:  # pragma: no cover - typing only
    from street_fighter_ii.game.fighter import Fighter


class FighterState:
    name = "?"

    def enter(self, fighter: Fighter) -> None:
        pass

    def update(self, fighter: Fighter) -> str | None:
        return None

    def exit(self, fighter: Fighter) -> None:
        pass


class GroundedState(FighterState):
    """Idle, walking, crouching and guard are one grounded behaviour."""

    name = "grounded"

    def enter(self, fighter: Fighter) -> None:
        fighter.crouching = False
        fighter.motion.vx = 0
        fighter.play("idle", restart=False)

    def update(self, fighter: Fighter) -> str | None:
        if fighter.airborne:
            return "air"
        down = fighter.input.held(Button.DOWN)
        left = fighter.input.held(Button.LEFT)
        right = fighter.input.held(Button.RIGHT)

        if down:
            fighter.crouching = True
            fighter.motion.stop()
            fighter.blocking = fighter.holding_back
            fighter.play("block" if fighter.blocking else "crouch", restart=False)
            return None

        fighter.crouching = False
        moving = left != right
        guarded = fighter.holding_back and (
            fighter.opponent is not None and fighter.opponent.is_attacking()
        )
        fighter.blocking = guarded
        if guarded:
            fighter.motion.stop()
            fighter.play("block", restart=False)
        elif moving:
            fighter.motion.set_walk(_walk_speed(fighter, right))
            walking_forward = (right and fighter.facing_right) or (
                left and not fighter.facing_right
            )
            fighter.play(
                "walk_forward" if walking_forward else "walk_backward", restart=False
            )
        else:
            fighter.motion.stop()
            fighter.play("idle", restart=False)
        return None


def _walk_speed(fighter: Fighter, right: bool) -> float:
    """Screen-space walk velocity for a held direction.

    ``right`` is the *absolute* key (RIGHT held), not "forward". Facing decides
    whether that key means forward or backward, but it must never flip the sign:
    pressing RIGHT always moves towards +x, whichever way the fighter faces.
    """
    from street_fighter_ii.game.rules import WALK_BACKWARD_SPEED, WALK_FORWARD_SPEED

    forward = (right and fighter.facing_right) or (
        not right and not fighter.facing_right
    )
    speed = WALK_FORWARD_SPEED if forward else WALK_BACKWARD_SPEED
    return speed if right else -speed


class AirState(FighterState):
    name = "air"

    def enter(self, fighter: Fighter) -> None:
        fighter.play("jump", restart=True)

    def update(self, fighter: Fighter) -> str | None:
        if not fighter.airborne:
            return "grounded"
        return None


class AttackState(FighterState):
    name = "attack"

    def enter(self, fighter: Fighter) -> None:
        # ``pending_move`` is the normal path; a snapshot restore sets
        # ``move`` directly and then re-enters this state, so accept either.
        move = fighter.pending_move or fighter.move
        if move is None:
            raise RuntimeError("entered attack state without a pending move")
        fighter.move = move
        fighter.move_tick = 0
        fighter.move_spawned = False
        fighter.hit_victims.clear()
        fighter.crouching = move.stance == "crouch"
        fighter.play(move.animation)
        if move.travel_x == 0:
            fighter.motion.stop()

    def update(self, fighter: Fighter) -> str | None:
        move = fighter.move
        if move is None:
            return "air" if fighter.airborne else "grounded"
        fighter.move_tick += 1
        phase = move.phase_at(fighter.move_tick)

        if phase == "active":
            if move.travel_x and not fighter.airborne:
                fighter.motion.vx = move.travel_x * 256 * fighter.facing
            if move.projectile is not None and not fighter.move_spawned:
                if fighter.match is not None:
                    fighter.match.spawn_projectile(fighter, move)
                fighter.move_spawned = True
        else:
            fighter.motion.stop()

        fighter.anim.set_progress(
            fighter.move_tick / move.duration, fighter.anim.animation
        )

        if fighter.move_tick >= move.duration:
            fighter.move = None
            fighter.pending_move = None
            fighter.combo_window = 4
            return "air" if fighter.airborne else "grounded"
        return None

    def exit(self, fighter: Fighter) -> None:
        # Do not clear ``pending_move`` here: StateMachine.force() runs exit()
        # before enter(), so wiping it would break snapshot restore (which sets
        # the move and then re-enters this state). The next state's enter()
        # owns the field.
        fighter.move = None
        fighter.motion.stop()


class HitstunState(FighterState):
    name = "hitstun"

    def enter(self, fighter: Fighter) -> None:
        blocked = fighter.last_blocked
        fighter.blocking = False
        fighter.crouching = False
        fighter.play("block" if blocked else "hit")

    def update(self, fighter: Fighter) -> str | None:
        fighter.motion.vx = int(fighter.motion.vx * 0.82)
        if fighter.state_timer > 0:
            return None
        if fighter.health.current <= 0:
            return "ko"
        if fighter.dizzy_triggered():
            return "dizzy"
        if fighter.pending_knockdown:
            return "knockdown"
        return "air" if fighter.airborne else "grounded"

    def exit(self, fighter: Fighter) -> None:
        fighter.pending_knockdown = False


class KnockdownState(FighterState):
    name = "knockdown"

    def enter(self, fighter: Fighter) -> None:
        fighter.invulnerable = True
        fighter.play("knockdown")
        fighter.blocking = False
        if not fighter.airborne:
            fighter.motion.vy = 3 * 256
            fighter.motion.height = 1
        fighter.set_timer(0)
        fighter._landed = False

    def update(self, fighter: Fighter) -> str | None:
        fighter.motion.vx = int(fighter.motion.vx * 0.85)
        if fighter.airborne:
            return None
        if not fighter._landed:
            fighter._landed = True
            fighter.set_timer(46)
            return None
        if fighter.state_timer > 0:
            return None
        return "getup"

    def exit(self, fighter: Fighter) -> None:
        fighter._landed = False


class GetupState(FighterState):
    name = "getup"

    def enter(self, fighter: Fighter) -> None:
        fighter.play("getup")
        fighter.set_timer(28)
        fighter.invulnerable = True

    def update(self, fighter: Fighter) -> str | None:
        if fighter.state_timer > 0:
            return None
        fighter.invulnerable = False
        return "grounded"


class DizzyState(FighterState):
    name = "dizzy"

    def enter(self, fighter: Fighter) -> None:
        fighter.play("dizzy")
        fighter.set_timer(90)
        fighter.motion.stop()
        fighter.emit("dizzy")

    def update(self, fighter: Fighter) -> str | None:
        if fighter.state_timer > 0:
            return None
        fighter.dizzy_recover()
        return "grounded"


class KOState(FighterState):
    name = "ko"

    def enter(self, fighter: Fighter) -> None:
        fighter.invulnerable = True
        fighter.play("ko")
        fighter.motion.stop()
        if not fighter.airborne:
            fighter.motion.vy = 4 * 256
            fighter.motion.height = 1
        fighter.emit("ko")

    def update(self, fighter: Fighter) -> str | None:
        fighter.motion.vx = int(fighter.motion.vx * 0.8)
        return None


class VictoryState(FighterState):
    name = "victory"

    def enter(self, fighter: Fighter) -> None:
        fighter.invulnerable = True
        fighter.motion.stop()
        fighter.play("win")

    def update(self, fighter: Fighter) -> str | None:
        return None


def build_states() -> list[FighterState]:
    return [
        GroundedState(),
        AirState(),
        AttackState(),
        HitstunState(),
        KnockdownState(),
        GetupState(),
        DizzyState(),
        KOState(),
        VictoryState(),
    ]


TRANSITIONS: dict[str, frozenset[str]] = {
    "grounded": frozenset({"attack", "air", "hitstun", "ko", "dizzy", "victory"}),
    "air": frozenset({"attack", "hitstun", "ko", "grounded", "dizzy"}),
    "attack": frozenset({"grounded", "air", "hitstun", "ko", "dizzy"}),
    "hitstun": frozenset({"grounded", "air", "knockdown", "dizzy", "ko"}),
    "knockdown": frozenset({"getup", "ko"}),
    "getup": frozenset({"grounded", "ko", "hitstun"}),
    "dizzy": frozenset({"grounded", "hitstun", "ko"}),
    "ko": frozenset(),
    "victory": frozenset(),
}
