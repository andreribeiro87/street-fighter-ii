"""Match simulation: round flow, collision resolution and snapshots.

This module is the game's authority.  It owns both fighters, the projectile
list and the collision world, and it is the only place that decides damage.
Rendering, the CPU and the network adapter all observe it through plain data
(snapshots and events), which keeps the simulation headless and testable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import msgspec

from street_fighter_ii.collision.hull import Polygon
from street_fighter_ii.collision.sat import Contact
from street_fighter_ii.collision.world import (
    ATTACK,
    HURT,
    PROJECTILE,
    PUSH,
    Collider,
    CollisionResult,
    CollisionWorld,
)
from street_fighter_ii.core.fixed import SUBPIXEL
from street_fighter_ii.core.input import NEUTRAL_FRAME, InputFrame
from street_fighter_ii.core.observer import EventBus, MatchEvent
from street_fighter_ii.game.data import Character
from street_fighter_ii.game.fighter import Fighter
from street_fighter_ii.game.moves import Move
from street_fighter_ii.game.projectile import Projectile
from street_fighter_ii.game.rules import (
    COUNTDOWN_TICKS,
    MATCH_END_TICKS,
    ROUND_END_TICKS,
    ROUND_SECONDS,
    ROUNDS_TO_WIN,
    STAGE_LEFT,
    STAGE_RIGHT,
    TICKS_PER_SECOND,
)


class Phase(str, Enum):
    COUNTDOWN = "countdown"
    FIGHTING = "fighting"
    ROUND_OVER = "round_over"
    MATCH_OVER = "match_over"


class FighterSnapshot(msgspec.Struct, frozen=True):
    x: int
    height: int
    vx: int
    vy: int
    facing: int
    health: int
    dizzy: int
    state: str
    state_timer: int
    move_id: str
    move_tick: int
    hitstop: int
    invulnerable: bool
    crouching: bool
    pending_knockdown: bool
    anim_elapsed: int = 0


class ProjectileSnapshot(msgspec.Struct, frozen=True):
    owner: int
    direction: int
    x: int
    height: int
    life: int
    move_id: str = "hadouken"


class MatchSnapshot(msgspec.Struct, frozen=True):
    tick: int
    phase: str
    phase_timer: int
    round_number: int
    timer_ticks: int
    wins: tuple[int, int]
    fighters: tuple[FighterSnapshot, ...]
    projectiles: tuple[ProjectileSnapshot, ...]
    winner: int
    round_winner: int = -1


@dataclass(frozen=True, slots=True)
class RoundPrototype:
    """Pristine round configuration cloned for every reset (Prototype)."""

    start_positions: tuple[float, float]
    facings: tuple[int, int]

    def clone(self) -> RoundPrototype:
        return replace(self)


class Match:
    def __init__(
        self,
        first: Character,
        second: Character,
        *,
        bus: EventBus | None = None,
        seed: int = 0,
        rounds_to_win: int = ROUNDS_TO_WIN,
    ) -> None:
        self.bus = bus or EventBus()
        self.seed = seed
        self.rounds_to_win = rounds_to_win
        self.fighters = (
            Fighter(0, first, STAGE_LEFT + 90, 1, self.bus),
            Fighter(1, second, STAGE_RIGHT - 90, -1, self.bus),
        )
        for fighter in self.fighters:
            fighter.match = self
        self.fighters[0].opponent = self.fighters[1]
        self.fighters[1].opponent = self.fighters[0]
        self.prototype = RoundPrototype(
            start_positions=(STAGE_LEFT + 90, STAGE_RIGHT - 90),
            facings=(1, -1),
        )
        self.world = CollisionWorld()
        self.projectiles: list[Projectile] = []
        self.events: list[MatchEvent] = []
        self.tick = 0
        self.phase = Phase.COUNTDOWN
        self.phase_timer = COUNTDOWN_TICKS
        self.round_number = 1
        self.timer_ticks = ROUND_SECONDS * TICKS_PER_SECOND
        self.wins = [0, 0]
        self.winner = -1
        # Winner of the round currently being shown; -1 means a draw. Kept as
        # state because ``events`` is cleared at the start of every tick.
        self.round_winner = -1
        self._collider_owners: dict[int, int] = {}
        self._collider_moves: dict[int, Move] = {}
        self._collider_projectiles: dict[int, Projectile] = {}
        self.reset()

    # -- lifecycle -----------------------------------------------------------
    def reset(self) -> None:
        prototype = self.prototype.clone()
        self.projectiles.clear()
        self.wins = [0, 0]
        self.round_number = 1
        self.winner = -1
        self.round_winner = -1
        self.tick = 0
        self.events.clear()
        self._start_round(prototype)

    def _start_round(self, prototype: RoundPrototype | None = None) -> None:
        prototype = prototype or self.prototype.clone()
        for index, fighter in enumerate(self.fighters):
            fighter.reset_for_round(
                prototype.start_positions[index], prototype.facings[index]
            )
        self.projectiles.clear()
        self.round_winner = -1
        self.timer_ticks = ROUND_SECONDS * TICKS_PER_SECOND
        self.phase = Phase.COUNTDOWN
        self.phase_timer = COUNTDOWN_TICKS
        self.publish(
            MatchEvent(
                kind="round_start",
                tick=self.tick,
                value=self.round_number,
            )
        )

    def publish(self, event: MatchEvent) -> None:
        self.events.append(event)
        self.bus.publish(event)

    # -- main tick -----------------------------------------------------------
    def step(self, first: InputFrame, second: InputFrame) -> list[MatchEvent]:
        self.events = []
        self.tick += 1
        inputs = (first, second)
        for fighter, input_frame in zip(self.fighters, inputs, strict=True):
            fighter.begin_tick(input_frame if self._accepts_input() else NEUTRAL_FRAME)

        if self.phase is Phase.COUNTDOWN:
            self._tick_countdown()
        elif self.phase is Phase.FIGHTING:
            self._tick_fighting()
        elif self.phase is Phase.ROUND_OVER:
            self._tick_round_over()
        elif self.phase is Phase.MATCH_OVER:
            self._tick_match_over()

        for fighter in self.fighters:
            fighter.update()
        self._resolve_collisions()
        self._update_projectiles()
        return list(self.events)

    def _accepts_input(self) -> bool:
        return self.phase is Phase.FIGHTING

    def _tick_countdown(self) -> None:
        self.phase_timer -= 1
        if self.phase_timer <= 0:
            self.phase = Phase.FIGHTING
            self.publish(MatchEvent(kind="fight", tick=self.tick))

    def _tick_fighting(self) -> None:
        self.timer_ticks = max(0, self.timer_ticks - 1)
        if self.timer_ticks == 0:
            self._end_round_by_time()
            return
        knocked_out = [f for f in self.fighters if f.health.current <= 0]
        if knocked_out:
            self._end_round(knocked_out)

    def _tick_round_over(self) -> None:
        self.phase_timer -= 1
        if self.phase_timer > 0:
            return
        if self.wins[0] >= self.rounds_to_win or self.wins[1] >= self.rounds_to_win:
            self.phase = Phase.MATCH_OVER
            self.phase_timer = MATCH_END_TICKS
            self.winner = 0 if self.wins[0] > self.wins[1] else 1
            self.publish(
                MatchEvent(kind="match_over", tick=self.tick, value=self.winner)
            )
        else:
            self.round_number += 1
            self._start_round()

    def _tick_match_over(self) -> None:
        if self.phase_timer > 0:
            self.phase_timer -= 1

    # -- round resolution ----------------------------------------------------
    def _end_round_by_time(self) -> None:
        first, second = self.fighters
        if first.health.current == second.health.current:
            self.round_winner = -1
            self.publish(MatchEvent(kind="draw", tick=self.tick))
            self.phase = Phase.ROUND_OVER
            self.phase_timer = ROUND_END_TICKS
            return
        loser = second if first.health.current > second.health.current else first
        self._end_round([loser], timeout=True)

    def _end_round(self, knocked_out: list[Fighter], timeout: bool = False) -> None:
        losers = {fighter.index for fighter in knocked_out}
        winner = 1 - next(iter(losers)) if len(losers) == 1 else -1
        self.round_winner = winner
        if winner >= 0:
            self.wins[winner] += 1
            self.fighters[winner].begin_victory()
        self.phase = Phase.ROUND_OVER
        self.phase_timer = ROUND_END_TICKS
        self.publish(
            MatchEvent(
                kind="round_over",
                tick=self.tick,
                value=winner,
                data={"timeout": timeout, "wins": list(self.wins)},
            )
        )

    # -- projectile spawning -------------------------------------------------
    def spawn_projectile(self, fighter: Fighter, move: Move) -> None:
        spec = move.projectile
        if spec is None:
            return
        offset = 44 if fighter.facing_right else -44
        origin = fighter.motion.x / SUBPIXEL + offset
        projectile = Projectile.spawn(
            owner=fighter.index,
            direction=fighter.facing,
            x_pixels=origin,
            spec=spec,
            move_id=move.id,
        )
        self.projectiles.append(projectile)
        self.publish(MatchEvent(kind="projectile", tick=self.tick, actor=fighter.index))

    def _update_projectiles(self) -> None:
        for projectile in self.projectiles:
            projectile.update()

    # -- collision -----------------------------------------------------------
    def _resolve_collisions(self) -> None:
        self._populate_world()
        results = self.world.collide()
        results.sort(key=lambda result: result.toi if result.toi is not None else 1.0)
        for result in results:
            kinds = {result.first.kind, result.second.kind}
            if kinds == {PUSH}:
                self._separate_push(result.first, result.second, result.contact)
            else:
                self._resolve_contact(result)

    def _populate_world(self) -> None:
        world = self.world
        world.clear()
        self._collider_owners.clear()
        self._collider_moves.clear()
        self._collider_projectiles.clear()
        for fighter in self.fighters:
            if fighter.hitstop > 0:
                continue
            push_shape = Polygon.from_points(
                fighter.local_to_world(fighter.push_template())
            )
            push_previous = Polygon.from_points(
                fighter.previous_local_to_world(fighter.push_template())
            )
            world.add(
                Collider(
                    owner=fighter.index,
                    kind=PUSH,
                    shape=push_shape,
                    previous=push_previous,
                )
            )
            if fighter.invulnerable:
                continue
            for slot, (current, previous) in enumerate(
                zip(
                    fighter.hurt_polygons(),
                    fighter.previous_hurt_polygons(),
                    strict=True,
                )
            ):
                collider = Collider(
                    owner=fighter.index,
                    kind=HURT,
                    shape=current,
                    previous=previous,
                    tag=f"hurt:{slot}",
                )
                world.add(collider)
                self._collider_owners[id(collider)] = fighter.index
            for slot, (current, previous) in enumerate(
                zip(
                    fighter.attack_polygons(),
                    fighter.previous_attack_polygons(),
                    strict=True,
                )
            ):
                collider = Collider(
                    owner=fighter.index,
                    kind=ATTACK,
                    shape=current,
                    previous=previous,
                    tag=f"attack:{slot}",
                )
                world.add(collider)
                self._collider_owners[id(collider)] = fighter.index
                if fighter.move is not None:
                    self._collider_moves[id(collider)] = fighter.move
        for projectile in self.projectiles:
            if not projectile.alive:
                continue
            collider = Collider(
                owner=projectile.owner,
                kind=PROJECTILE,
                shape=projectile.polygon(),
                previous=projectile.previous_polygon(),
                tag="projectile",
            )
            world.add(collider)
            self._collider_owners[id(collider)] = projectile.owner
            self._collider_projectiles[id(collider)] = projectile

    def _separate_push(
        self, first: Collider, second: Collider, contact: Contact | None
    ) -> None:
        if contact is None:
            return
        fighter_a = self.fighters[first.owner]
        fighter_b = self.fighters[second.owner]
        if fighter_a.airborne and fighter_b.airborne:
            return
        penetration = contact.penetration
        normal = contact.normal
        push = int(penetration * 0.5 * SUBPIXEL)
        direction = 1 if normal[0] >= 0 else -1
        fighter_a.motion.x -= direction * push
        fighter_b.motion.x += direction * push
        fighter_a.motion.clamp_horizontal(STAGE_LEFT, STAGE_RIGHT)
        fighter_b.motion.clamp_horizontal(STAGE_LEFT, STAGE_RIGHT)

    def _resolve_contact(self, result: CollisionResult) -> None:
        first = result.first
        second = result.second
        if {first.kind, second.kind} == {PROJECTILE, PROJECTILE}:
            self._destroy_projectiles(first, second)
            return
        if {first.kind, second.kind} == {PROJECTILE, HURT}:
            projectile_collider = first if first.kind == PROJECTILE else second
            hurt_collider = second if first.kind == PROJECTILE else first
            self._projectile_hit(projectile_collider, hurt_collider)
            return
        if {first.kind, second.kind} == {ATTACK, HURT}:
            attack_collider = first if first.kind == ATTACK else second
            hurt_collider = second if first.kind == ATTACK else first
            self._attack_hit(attack_collider, hurt_collider)

    def _attack_hit(self, attack_collider: Collider, hurt_collider: Collider) -> None:
        attacker = self.fighters[
            self._collider_owners.get(id(attack_collider), attack_collider.owner)
        ]
        victim = self.fighters[
            self._collider_owners.get(id(hurt_collider), hurt_collider.owner)
        ]
        if attacker is victim or victim.invulnerable:
            return
        move = self._collider_moves.get(id(attack_collider))
        if move is None or victim.index in attacker.hit_victims:
            return
        attacker.hit_victims.add(victim.index)
        self._apply_move(attacker, victim, move)

    def _apply_move(self, attacker: Fighter, victim: Fighter, move: Move) -> None:
        victim.apply_hit(move, attacker)
        if move.cancel_into:
            attacker.available_cancels = tuple(move.cancel_into)

    def _projectile_hit(
        self, projectile_collider: Collider, hurt_collider: Collider
    ) -> None:
        victim_index = self._collider_owners.get(id(hurt_collider), hurt_collider.owner)
        victim = self.fighters[victim_index]
        projectile = self._projectile_for_collider(projectile_collider)
        if (
            projectile is None
            or projectile.owner == victim.index
            or victim.invulnerable
        ):
            return
        projectile.alive = False
        attacker = self.fighters[projectile.owner]
        move = Move(
            id="hadouken",
            animation="hadouken",
            stance="stand",
            button=0,
            startup=0,
            active=1,
            recovery=0,
            damage=projectile.spec.damage,
            hitstun=projectile.spec.hitstun,
            blockstun=projectile.spec.blockstun,
            chip=2,
            pushback=4,
        )
        victim.apply_hit(move, attacker)
        self.publish(
            MatchEvent(
                kind="projectile_hit",
                tick=self.tick,
                actor=projectile.owner,
                target=victim.index,
            )
        )

    def _projectile_for_collider(self, collider: Collider) -> Projectile | None:
        return self._collider_projectiles.get(id(collider))

    def _destroy_projectiles(self, first: Collider, second: Collider) -> None:
        for collider in (first, second):
            projectile = self._projectile_for_collider(collider)
            if projectile is not None:
                projectile.alive = False
        self.projectiles = [item for item in self.projectiles if item.alive]
        self.publish(MatchEvent(kind="projectile_clash", tick=self.tick))

    # -- queries -------------------------------------------------------------
    @property
    def round_seconds(self) -> int:
        return (self.timer_ticks + TICKS_PER_SECOND - 1) // TICKS_PER_SECOND

    def alive_projectiles(self) -> list[Projectile]:
        return [projectile for projectile in self.projectiles if projectile.alive]

    def fighter(self, index: int) -> Fighter:
        return self.fighters[index]

    def advance_animations(self) -> None:
        """Advance sprite animation only (no combat, no movement).

        The network client does not simulate; it restores authoritative
        snapshots. Between snapshots it still needs the idle/loop animations to
        play, so it ticks presentation state without touching gameplay.
        """
        for fighter in self.fighters:
            if fighter.move is None and fighter.hitstop <= 0:
                fighter.anim.tick()

    # -- snapshots (network + replay) ---------------------------------------
    def snapshot(self) -> MatchSnapshot:
        fighters = []
        for fighter in self.fighters:
            fighters.append(
                FighterSnapshot(
                    x=fighter.motion.x,
                    height=fighter.motion.height,
                    vx=fighter.motion.vx,
                    vy=fighter.motion.vy,
                    facing=fighter.facing,
                    health=fighter.health.current,
                    dizzy=fighter.health.dizzy,
                    state=fighter.fsm.current_name,
                    state_timer=fighter.state_timer,
                    move_id=fighter.move.id if fighter.move else "",
                    move_tick=fighter.move_tick,
                    hitstop=fighter.hitstop,
                    invulnerable=fighter.invulnerable,
                    crouching=fighter.crouching,
                    pending_knockdown=fighter.pending_knockdown,
                    anim_elapsed=fighter.anim.elapsed,
                )
            )
        projectiles = tuple(
            ProjectileSnapshot(
                owner=projectile.owner,
                direction=projectile.direction,
                x=projectile.x,
                height=projectile.height,
                life=projectile.life,
                move_id=projectile.move_id,
            )
            for projectile in self.projectiles
            if projectile.alive
        )
        return MatchSnapshot(
            tick=self.tick,
            phase=self.phase.value,
            phase_timer=self.phase_timer,
            round_number=self.round_number,
            timer_ticks=self.timer_ticks,
            wins=(self.wins[0], self.wins[1]),
            fighters=tuple(fighters),
            projectiles=projectiles,
            winner=self.winner,
            round_winner=self.round_winner,
        )

    def restore(self, snapshot: MatchSnapshot) -> None:
        self.tick = snapshot.tick
        self.phase = Phase(snapshot.phase)
        self.phase_timer = snapshot.phase_timer
        self.round_number = snapshot.round_number
        self.timer_ticks = snapshot.timer_ticks
        self.wins = [snapshot.wins[0], snapshot.wins[1]]
        self.winner = snapshot.winner
        self.round_winner = snapshot.round_winner
        for fighter, state in zip(self.fighters, snapshot.fighters, strict=True):
            fighter.motion.x = state.x
            fighter.motion.height = state.height
            fighter.motion.vx = state.vx
            fighter.motion.vy = state.vy
            fighter.facing = state.facing
            fighter.health.current = state.health
            fighter.health.dizzy = state.dizzy
            fighter.state_timer = state.state_timer
            fighter.hitstop = state.hitstop
            fighter.invulnerable = state.invulnerable
            fighter.crouching = state.crouching
            fighter.pending_knockdown = state.pending_knockdown
            move = fighter.character.moves.get(state.move_id)
            # AttackState.enter() reads pending_move, so supply it before the
            # transition; the restored tick/timer are applied afterwards because
            # enter() resets them.
            fighter.pending_move = move if state.state == "attack" else None
            fighter.fsm.force(fighter, state.state)
            fighter.move = move
            fighter.move_tick = state.move_tick
            fighter.state_timer = state.state_timer
            fighter.pending_move = None
            # enter() restarts the animation at frame 0, so restore the exact
            # position the host had; otherwise attacks show only their first
            # frame and idle never advances.
            fighter.anim.elapsed = state.anim_elapsed
        self.projectiles = []
        for item in snapshot.projectiles:
            fighter = self.fighters[item.owner]
            moves = fighter.character.moves
            move = moves.get(item.move_id) or moves.get("hadouken")
            spec = move.projectile if move is not None else None
            if spec is None:
                continue
            self.projectiles.append(
                Projectile(
                    owner=item.owner,
                    direction=item.direction,
                    spec=spec,
                    x=item.x,
                    height=item.height,
                    life=item.life,
                    previous_x=item.x,
                    move_id=item.move_id,
                )
            )
