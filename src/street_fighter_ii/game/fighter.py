"""Fighter actor: the sandbox that states build on.

A :class:`Fighter` owns the components, the behavioural state machine and the
public operations a state is allowed to call.  States never poke raw internals;
they use the sandbox helpers (:meth:`play`, :meth:`set_stance`, :meth:`attack`,
:meth:`emit`) which keep invariants intact — the Subclass Sandbox pattern.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from street_fighter_ii.collision.geometry import Point
from street_fighter_ii.collision.hull import Polygon
from street_fighter_ii.core.command import AttackCommand, CommandBuffer, JumpCommand
from street_fighter_ii.core.fixed import SUBPIXEL, to_units
from street_fighter_ii.core.input import (
    ATTACK_BITS,
    NEUTRAL_FRAME,
    Button,
    InputFrame,
    numpad,
    sanitize_mask,
)
from street_fighter_ii.core.motion import detect_special
from street_fighter_ii.core.observer import EventBus, MatchEvent
from street_fighter_ii.core.state import StateMachine
from street_fighter_ii.game import states
from street_fighter_ii.game.components import AnimationPlayer, Health, Motion
from street_fighter_ii.game.data import Character
from street_fighter_ii.game.moves import (
    AIRBORNE_HURT,
    CROUCHING_HURT,
    CROUCHING_PUSH,
    STANDING_HURT,
    STANDING_PUSH,
    LocalShape,
    Move,
)
from street_fighter_ii.game.rules import (
    DIZZY_THRESHOLD,
    GROUND_Y,
    JUMP_VELOCITY,
    MAX_HEALTH,
    STAGE_LEFT,
    STAGE_RIGHT,
    THROW_RANGE,
    WALK_BACKWARD_SPEED,
    WALK_FORWARD_SPEED,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from street_fighter_ii.game.match import Match


#: Convex hulls of the authored local shapes, keyed by the shape itself.
#:
#: A hull depends only on the local geometry, never on where the fighter stands,
#: so it is computed once and then translated.  This matters: the simulation
#: rebuilt ~9 hulls per tick, and profiling showed ``convex_hull`` was the single
#: largest cost in a training rollout (0.8 s of 2.3 s per episode).
_HULL_CACHE: dict[tuple[Point, ...], Polygon] = {}


def _local_polygon(shape: LocalShape) -> Polygon:
    """Hull of a local shape, in local coordinates (feet at the origin)."""
    key = tuple(shape)
    cached = _HULL_CACHE.get(key)
    if cached is None:
        cached = Polygon.from_points([(x, -y) for x, y in shape])
        _HULL_CACHE[key] = cached
    return cached


def _placed(shape: LocalShape, feet_x: float, feet_y: float, facing: int) -> Polygon:
    """Local shape placed in world space, reusing the cached hull."""
    local = _local_polygon(shape)
    if facing >= 0:
        return local.translated(feet_x, feet_y)
    # Mirroring reverses winding, so the normals must be rebuilt; this path is
    # rare enough (only the left-facing fighter) to keep it simple.
    return Polygon.from_points(
        [(feet_x - x, feet_y + y) for x, y in local.points]
    )


class Fighter:
    def __init__(
        self,
        index: int,
        character: Character,
        x_pixels: float,
        facing: int,
        bus: EventBus | None = None,
    ) -> None:
        self.index = index
        self.character = character
        self.bus = bus or EventBus()
        self.motion = Motion(x=to_units(x_pixels))
        self.health = Health.full(MAX_HEALTH)
        self.anim = AnimationPlayer(character.animation("idle"))
        self.fsm = StateMachine[Fighter](
            states.build_states(),
            "grounded",
            transitions=states.TRANSITIONS,
        )
        self.facing = 1 if facing >= 0 else -1
        self.opponent: Fighter | None = None
        self.match: Match | None = None

        # input and command pipeline
        self.input: InputFrame = NEUTRAL_FRAME
        self.previous_input: InputFrame = NEUTRAL_FRAME
        self.direction_history: list[int] = []
        self.commands = CommandBuffer(capacity=2)

        # combat bookkeeping
        self.pending_move: Move | None = None
        self.move: Move | None = None
        self.move_tick = 0
        self.move_spawned = False
        self.hit_victims: set[int] = set()
        self.hitstop = 0
        self.state_timer = 0
        self.blocking = False
        self.crouching = False
        self.stun_timer = 0
        self.pending_knockdown = False
        self.combo_window = 0
        self.invulnerable = False
        self._landed = False
        self.last_blocked = False
        self.available_cancels: tuple[str, ...] = ()

        # previous pose for continuous collision detection
        self.previous_x = self.motion.x
        self.previous_height = self.motion.height

    # -- identity ------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.character.name

    @property
    def health_ratio(self) -> float:
        return self.health.ratio

    @property
    def airborne(self) -> bool:
        return self.motion.height > 0

    @property
    def stance(self) -> str:
        if self.airborne:
            return "air"
        return "crouch" if self.crouching else "stand"

    @property
    def facing_right(self) -> bool:
        return self.facing >= 0

    def facing_relative(self, button_side: str) -> int:
        """+1 forward, -1 back for a pressed direction (LEFT/RIGHT)."""
        if button_side == "forward":
            return 1
        return -1

    @property
    def holding_back(self) -> bool:
        back = Button.LEFT if self.facing_right else Button.RIGHT
        return bool(self.input.mask & back)

    @property
    def holding_forward(self) -> bool:
        forward = Button.RIGHT if self.facing_right else Button.LEFT
        return bool(self.input.mask & forward)

    # -- per-tick pipeline ---------------------------------------------------
    def begin_tick(self, input_frame: InputFrame) -> None:
        self.previous_input = self.input
        self.input = InputFrame(sanitize_mask(input_frame.mask))
        self.direction_history.append(numpad(self.input.mask))
        if len(self.direction_history) > 24:
            del self.direction_history[: len(self.direction_history) - 24]
        self.previous_x = self.motion.x
        self.previous_height = self.motion.height

    def update(self) -> None:
        if self.hitstop > 0:
            self.hitstop -= 1
            return
        if self.state_timer > 0:
            self.state_timer -= 1
        if self.combo_window > 0:
            self.combo_window -= 1
        self.interpret()
        command = self.commands.pop()
        if command is not None:
            command.execute(self)
        self.fsm.update(self)
        if self.move is None:
            self.anim.tick()
        self.integrate()
        self.update_facing()

    def integrate(self) -> None:
        landed = self.motion.integrate()
        if landed:
            self.on_land()
        self.motion.clamp_horizontal(STAGE_LEFT, STAGE_RIGHT)

    def update_facing(self) -> None:
        if self.opponent is None or self.airborne or self.is_attacking():
            return
        self.facing = 1 if self.opponent.motion.x >= self.motion.x else -1

    # -- input interpretation ------------------------------------------------
    def pressed_mask(self) -> int:
        return self.input.mask & ~self.previous_input.mask

    def interpret(self) -> None:
        pressed = self.pressed_mask()
        if not pressed or not self.actionable():
            return
        if pressed & int(ATTACK_BITS):
            if pressed & int(Button.FIREBALL):
                if self.character.moves.get("mini_hadouken") is not None:
                    self.commands.push(AttackCommand("mini_hadouken"))
                return
            special = None
            if not self.airborne:
                special = detect_special(
                    self.direction_history, self.facing_right, window=16
                )
            if special and self.character.moves.get(special) is not None:
                self.commands.push(AttackCommand(special))
                return
            move = self.choose_normal(pressed)
            if move is not None:
                self.commands.push(AttackCommand(move.id))
            return
        if pressed & int(Button.UP) and not self.airborne:
            direction = 0
            if self.holding_forward:
                direction = 1
            elif self.holding_back:
                direction = -1
            self.commands.push(JumpCommand(direction))

    def choose_normal(self, pressed: int) -> Move | None:
        moves = self.character.moves
        stance = self.stance
        if stance == "air":
            if pressed & int(Button.HP | Button.HK):
                return moves.get("jump_hk")
            if pressed & int(Button.LK | Button.MK):
                return moves.get("jump_mk")
            return moves.get("jump_lp")
        prefix = "crouch" if stance == "crouch" else "stand"
        if pressed & int(Button.LP):
            return moves.get(f"{prefix}_lp")
        if pressed & int(Button.MP):
            return moves.get(f"{prefix}_mp")
        if pressed & int(Button.HP):
            return moves.get(f"{prefix}_hp")
        if pressed & int(Button.LK):
            return moves.get(f"{prefix}_lk")
        if pressed & int(Button.MK):
            return moves.get(f"{prefix}_mk")
        if pressed & int(Button.HK):
            return moves.get(f"{prefix}_hk")
        return None

    def actionable(self) -> bool:
        return not self.is_attacking() and not self.is_incapacitated()

    def is_attacking(self) -> bool:
        return self.fsm.is_in("attack")

    def is_incapacitated(self) -> bool:
        # ``victory`` belongs here: the round is over, the fighter is playing a
        # pose, and the transition table gives it no outgoing edges.  Leaving it
        # out let a command queued on the final tick of a round fire during the
        # victory pose and raise "illegal transition 'victory' -> 'attack'".
        return self.fsm.is_in("hitstun", "knockdown", "getup", "dizzy", "ko", "victory")

    # -- command handlers ----------------------------------------------------
    def command_move(self, direction: int, crouching: bool = False) -> bool:
        if not self.actionable() or self.airborne:
            return False
        if crouching:
            self.motion.stop()
            self.crouching = True
            return True
        self.crouching = False
        if direction > 0:
            self.motion.set_walk(WALK_FORWARD_SPEED * self.facing)
        elif direction < 0:
            self.motion.set_walk(-WALK_BACKWARD_SPEED * self.facing)
        else:
            self.motion.stop()
        return True

    def command_jump(self, direction: int) -> bool:
        if not self.actionable() or self.airborne:
            return False
        self.start_jump(direction)
        return True

    def command_attack(self, move_id: str) -> bool:
        if self.is_attacking():
            # Cancel a connected normal into a special (LP -> Hadouken).
            if move_id not in self.available_cancels:
                return False
        elif not self.actionable():
            return False
        move = self.character.moves.get(move_id)
        if move is None:
            return False
        if move.stance == "air" and not self.airborne:
            return False
        if move.stance != "air" and self.airborne:
            return False
        # Close throws take precedence when the opponent is in range.
        if move_id in {"stand_mp", "stand_hp", "stand_mk", "stand_hk"}:
            throw = self.throw_available(move_id)
            if throw is not None:
                move = throw
                move_id = throw.id
        self.available_cancels = ()
        self.start_move(move)
        return True

    def command_throw(self, move_id: str) -> bool:
        return self.command_attack(move_id)

    def throw_available(self, move_id: str) -> Move | None:
        opponent = self.opponent
        if opponent is None or opponent.is_incapacitated() or opponent.airborne:
            return None
        distance = abs(opponent.motion.x - self.motion.x) / SUBPIXEL
        if distance > THROW_RANGE:
            return None
        if not (self.holding_forward or self.holding_back):
            return None
        if move_id in {"stand_mp", "stand_hp"}:
            return self.character.moves.get("throw_punch")
        return self.character.moves.get("throw_kick")

    def start_move(self, move: Move) -> None:
        self.pending_move = move
        self.fsm.transition(self, "attack")

    # -- sandbox helpers used by states --------------------------------------
    def play(self, animation_name: str, *, restart: bool = True) -> None:
        self.anim.play(self.character.animation(animation_name), restart=restart)

    def start_jump(self, direction: int) -> None:
        self.crouching = False
        horizontal = 0
        if direction > 0:
            horizontal = to_units(3.0 * self.facing)
        elif direction < 0:
            horizontal = to_units(-2.5 * self.facing)
        self.motion.vx = horizontal
        self.motion.vy = to_units(JUMP_VELOCITY)
        self.motion.height = 1
        self.crouching = False
        self.fsm.transition(self, "air")
        self.emit("jump", value=direction)

    def set_timer(self, ticks: int) -> None:
        self.state_timer = max(0, ticks)

    def emit(self, kind: str, value: int = 0, **data: object) -> None:
        self.bus.publish(
            MatchEvent(
                kind=kind,
                actor=self.index,
                value=value,
                data=dict(data),
            )
        )

    def on_land(self) -> None:
        self.emit("land")

    # -- damage --------------------------------------------------------------
    def can_block(self, move: Move) -> bool:
        if move.unblockable or not self.holding_back:
            return False
        if move.stance == "air":
            return not self.crouching
        if move.stance == "crouch":
            return self.crouching
        return True

    def apply_block(self, move: Move, attacker: Fighter) -> None:
        self.health.damage(move.chip)
        self.set_timer(move.blockstun)
        self.hitstop = move.hitstop
        attacker.hitstop = move.hitstop
        self.motion.vx = to_units(move.pushback * 0.5) * attacker.facing
        self.blocking = True
        self.last_blocked = True
        self.fsm.transition(self, "hitstun")
        self.emit("blocked", value=move.chip, move=move.id)

    def apply_hit(self, move: Move, attacker: Fighter) -> None:
        blocked = self.can_block(move)
        if blocked:
            self.apply_block(move, attacker)
            return
        knocked_out = self.health.damage(move.damage)
        self.health.dizzy += move.damage // 2
        self.set_timer(move.hitstun)
        self.hitstop = move.hitstop
        attacker.hitstop = move.hitstop
        self.blocking = False
        self.last_blocked = False
        self.pending_knockdown = move.knockdown or knocked_out or self.dizzy_triggered()
        direction = attacker.facing
        self.motion.vx = to_units(move.pushback * 0.6 * direction)
        if move.launch_y:
            self.motion.vy = to_units(move.launch_y)
            self.motion.height = 1
            self.pending_knockdown = True
        self.fsm.transition(self, "ko" if knocked_out else "hitstun")
        attacker.combo_window = 12
        self.emit(
            "hit",
            value=move.damage,
            move=move.id,
            blocked=False,
            knocked_out=knocked_out,
        )

    def dizzy_triggered(self) -> bool:
        return self.health.dizzy >= DIZZY_THRESHOLD

    def dizzy_recover(self) -> None:
        self.health.dizzy = 0

    # -- geometry ------------------------------------------------------------
    def _feet_pixels(self) -> tuple[float, float]:
        return (
            self.motion.x / SUBPIXEL,
            GROUND_Y - self.motion.height / SUBPIXEL,
        )

    def local_to_world(self, shape: LocalShape) -> tuple[Point, ...]:
        feet_x, feet_y = self._feet_pixels()
        return tuple(
            (feet_x + self.facing * local_x, feet_y - local_y)
            for local_x, local_y in shape
        )

    def previous_local_to_world(self, shape: LocalShape) -> tuple[Point, ...]:
        feet_x = self.previous_x / SUBPIXEL
        feet_y = GROUND_Y - self.previous_height / SUBPIXEL
        return tuple(
            (feet_x + self.facing * local_x, feet_y - local_y)
            for local_x, local_y in shape
        )

    def hurt_templates(self) -> tuple[LocalShape, ...]:
        if self.crouching and not self.airborne:
            return CROUCHING_HURT
        if self.airborne:
            return AIRBORNE_HURT
        return STANDING_HURT

    def push_template(self) -> LocalShape:
        if self.crouching and not self.airborne:
            return CROUCHING_PUSH
        return STANDING_PUSH

    def active_hitboxes(self) -> tuple[LocalShape, ...]:
        move = self.move
        if move is None or self.hitstop > 0:
            return ()
        if move.phase_at(self.move_tick) != "active":
            return ()
        return move.hitboxes

    def hurt_polygons(self) -> list[Polygon]:
        feet_x, feet_y = self._feet_pixels()
        return [
            _placed(shape, feet_x, feet_y, self.facing)
            for shape in self.hurt_templates()
        ]

    def previous_hurt_polygons(self) -> list[Polygon]:
        feet_x = self.previous_x / SUBPIXEL
        feet_y = GROUND_Y - self.previous_height / SUBPIXEL
        return [
            _placed(shape, feet_x, feet_y, self.facing)
            for shape in self.hurt_templates()
        ]

    def attack_polygons(self) -> list[Polygon]:
        feet_x, feet_y = self._feet_pixels()
        return [
            _placed(shape, feet_x, feet_y, self.facing)
            for shape in self.active_hitboxes()
        ]

    def previous_attack_polygons(self) -> list[Polygon]:
        feet_x = self.previous_x / SUBPIXEL
        feet_y = GROUND_Y - self.previous_height / SUBPIXEL
        return [
            _placed(shape, feet_x, feet_y, self.facing)
            for shape in self.active_hitboxes()
        ]

    def push_polygons(self) -> tuple[Polygon, Polygon]:
        """Current and previous pushbox, both from the cached hull."""
        feet_x, feet_y = self._feet_pixels()
        previous_x = self.previous_x / SUBPIXEL
        previous_y = GROUND_Y - self.previous_height / SUBPIXEL
        template = self.push_template()
        return (
            _placed(template, feet_x, feet_y, self.facing),
            _placed(template, previous_x, previous_y, self.facing),
        )

    # -- round lifecycle -----------------------------------------------------
    def reset_for_round(self, x_pixels: float, facing: int) -> None:
        self.motion = Motion(x=to_units(x_pixels))
        self.health.restore()
        self.facing = facing
        self.input = NEUTRAL_FRAME
        self.previous_input = NEUTRAL_FRAME
        self.direction_history.clear()
        self.commands.clear()
        self.pending_move = None
        self.move = None
        self.move_tick = 0
        self.move_spawned = False
        self.hit_victims.clear()
        self.hitstop = 0
        self.available_cancels = ()
        self.blocking = False
        self.crouching = False
        self.pending_knockdown = False
        self.state_timer = 0
        self.invulnerable = False
        self.last_blocked = False
        self._landed = False
        self.fsm.force(self, "grounded")
        self.play("idle")

    def begin_victory(self) -> None:
        self.fsm.force(self, "victory")
        self.play("win")
