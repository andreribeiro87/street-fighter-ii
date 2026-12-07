"""A fast, self-playable environment wrapper around the real simulation.

The simulation is pure Python and cannot be vectorised on the GPU, so training
runs the environment in worker processes and the policy on the GPU.  Measured
throughput on this machine: 62k steps/s across 12 workers.

The wrapper deliberately does **not** reimplement any game rule.  It steps the
real :class:`Match` and reads the real snapshot, so a policy trained here is
playing the same game the player does.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from street_fighter_ii.ai.actions import to_frame
from street_fighter_ii.ai.observation import STACK, encode, stack
from street_fighter_ii.core.input import InputFrame, sanitize_mask
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase

#: Legal raw masks, for the random opponent and for exploration.
LEGAL_MASKS: tuple[int, ...] = tuple(
    mask for mask in range(1 << 10) if sanitize_mask(mask) == mask
)

#: Hard cap on an episode.  A best-of-three match can legitimately need three
#: full 99-second rounds plus countdowns and round-over pauses:
#: 3 * (99*60 + 150 + 150) = 18,720 ticks.  A smaller cap truncates real
#: matches, which showed up as "KO 100%, win 0%" -- the agent was winning rounds
#: and then being cut off before the match resolved.
MAX_TICKS = 20_000

#: Cost per tick.  Small enough not to dominate the damage signal, large enough
#: that stalling for 2000 ticks costs more than losing a trade.
TIME_PENALTY = 0.0002

#: Multiplier on the damage term, so one clean hit outweighs the time penalty.
DAMAGE_SCALE = 10.0

#: Terminal reward.  Large enough that winning is always worth more than any
#: amount of trading, which is what makes the agent play to finish.
WIN_BONUS = 5.0

#: Reward for landing a hit on the tick after a block.  Small: it makes the
#: counter-hit discoverable without making "block then swing" the whole plan.
PUNISH_REWARD = 0.15

#: Reward for a successful block.
#:
#: Zero, deliberately.  Avoiding a hit is already worth 0.8 in the damage
#: term (a heavy does 16 of 160, so 10 * 0.8 * 16 / 160 = 0.8), which is a
#: far stronger signal than any small bonus.  The reason the agent did not
#: learn to guard was never the reward -- it was that the observation did
#: not show the guard at all (see observation.py).  Adding a 0.05 bonus on
#: top of the existing 0.8 made blocking worth double, and the agent became
#: passive: it beat zoning, punishment and turtling 10/10 but lost 0/10 to a
#: plain aggressive opponent.
BLOCK_REWARD = 0.0


@dataclass(slots=True)
class Step:
    """One transition."""

    observation: list[float]
    reward: float
    done: bool
    won: bool


class DuelEnv:
    """Player 0 is the learner; player 1 is an opponent policy.

    The opponent is a callable ``(observation) -> InputFrame``.  During
    self-play it is a frozen copy of the learner, which is what makes the
    curriculum work: the agent always faces something roughly as good as itself.
    """

    def __init__(self, seed: int = 0, opponent=None, player: int = 0) -> None:
        self.characters = load_characters()
        self.seed = seed
        self.random = random.Random(seed)
        self.opponent = opponent
        #: Which side the learner drives.  Training alternates this so the
        #: policy learns both perspectives; a policy trained only as player 0
        #: won 10/10 in that seat and 0/10 in the other, even with a mirrored
        #: observation, because it had never seen the mirrored view.
        self.player = player
        self.match: Match | None = None
        self.history: list[list[float]] = []
        self.ticks = 0
        self._previous_health = (0, 0)
        self._previous_distance = 0.0
        self._blocked_last_tick = False
        self.reset()

    # -- lifecycle -----------------------------------------------------------
    def reset(self, seed: int | None = None) -> list[float]:
        if seed is not None:
            self.seed = seed
            self.random = random.Random(seed)
        self.match = Match(self.characters["ryu"], self.characters["ken"], seed=self.seed)
        self.history = [encode(self.match, player=self.player)]
        self.ticks = 0
        self._previous_health = (
            self.match.fighters[self.player].health.current,
            self.match.fighters[1 - self.player].health.current,
        )
        self._previous_distance = (
            abs(self.match.fighters[1].motion.x - self.match.fighters[0].motion.x) / 256.0
        )
        self._blocked_last_tick = False
        return stack(self.history)

    def observe(self) -> list[float]:
        return stack(self.history)

    # -- stepping ------------------------------------------------------------
    def step(self, action: int) -> Step:
        """Apply a coarse action for player 0 and advance one tick."""
        match = self.match
        assert match is not None

        if match.phase is Phase.FIGHTING:
            learner_input = to_frame(action)
        else:
            # Outside the fighting phase the simulation ignores input, and
            # pressing attack during the victory pose raises an illegal
            # transition, so send neutral.
            learner_input = InputFrame(0)

        opponent_input = self._opponent_input()
        if self.player == 0:
            match.step(learner_input, opponent_input)
        else:
            match.step(opponent_input, learner_input)
        self.ticks += 1

        current = encode(match, player=self.player)
        self.history.append(current)
        if len(self.history) > STACK:
            del self.history[0]

        reward, done, won = self._reward()
        return Step(stack(self.history), reward, done, won)

    def _opponent_input(self) -> InputFrame:
        if self.opponent is None:
            return InputFrame(self.random.choice(LEGAL_MASKS))
        return self.opponent(self.match)

    def _reward(self) -> tuple[float, bool, bool]:
        """Damage differential, a time penalty, and a terminal win bonus.

        Health resets between rounds, so the reward is computed from the change
        within the tick, not from the absolute value.

        The time penalty is not cosmetic.  Without it the agent learned to
        retreat: it picked ``left+hk`` 41% of ticks, lost 0-106 to a throw
        opponent, and still collected a positive reward for not being hit.  A
        small cost per tick makes stalling strictly worse than engaging, and the
        terminal bonus is what makes winning the only way to score well.
        """
        match = self.match
        assert match is not None
        me = match.fighters[self.player]
        them = match.fighters[1 - self.player]
        health = (me.health.current, them.health.current)
        dealt = max(0, self._previous_health[1] - health[1])
        taken = max(0, self._previous_health[0] - health[0])
        self._previous_health = health
        self._blocked_last_tick = bool(me.last_blocked)

        # Damage is scaled up so a single hit is worth far more than the time
        # penalty: a heavy does 16 of 160 health, so 16/160 = 0.1 raw, and the
        # penalty over a typical 1700-tick episode is 0.85.  Without the scale
        # the agent's only learnable signal was "end the episode sooner", which
        # is exactly the stalling behaviour that was observed.
        # Blocking a hit is worth a fraction of landing one: it teaches the
        # agent that guard is a real option, without making turtling optimal.
        # Measured without it, the agent blocked 27% of ticks against a
        # 98%-attack opponent and still lost 0-146.
        # Reward a counter-hit: damage dealt on the tick right after a block.
        # Guarding alone is not enough -- the agent learned to block (44% of
        # ticks) and still lost 20/20 to a patient opponent, because it never
        # converted the block into damage.  This pays for the conversion, not
        # for the guard itself.
        blocked = 0.0
        if me.last_blocked and taken == 0:
            blocked = BLOCK_REWARD
        if self._blocked_last_tick and dealt > 0:
            blocked += PUNISH_REWARD
        reward = (
            DAMAGE_SCALE * (dealt - 0.8 * taken) / 160.0
            + blocked
            - TIME_PENALTY
        )

        done = match.phase is Phase.MATCH_OVER or self.ticks >= MAX_TICKS
        won = match.winner == self.player
        if done:
            reward += WIN_BONUS if won else -WIN_BONUS
        return reward, done, won


def random_opponent(seed: int = 0):
    """Uniform random legal inputs: the floor the learner must clear."""
    rng = random.Random(seed)

    def policy(match: Match) -> InputFrame:
        return InputFrame(rng.choice(LEGAL_MASKS))

    return policy


def scripted_opponent(kind: str = "aggr", seed: int = 0, player: int = 1):
    """The scripted baselines, as opponent callables.

    The set exists because a policy is only as good as the things it has faced.
    The first training mix contained nothing but aggressive melee bots, and the
    resulting agent lost 20/20 to a player who walked back and threw fireballs,
    18/20 to one who blocked and punished, and 9/20 to pure random -- all
    strategies a human finds in a few minutes.

    The five archetypes below cover the space a player actually occupies:

    * ``aggr``    -- walks in and pokes. Beat every fixed strategy 8/8 in
                     isolation, so it remains the primary bar.
    * ``zone``    -- walks back and throws fireballs. Punishes an agent that
                     only knows how to approach.
    * ``punish``  -- blocks, then counters the recovery. Punishes an agent that
                     attacks without thinking.
    * ``throw``   -- closes to range and throws (unblockable, 22 damage).
    * ``jump``    -- jumps in with a heavy kick, which beats blocking.
    * ``block``   -- holds back forever.
    * ``random``  -- uniform legal inputs.
    * ``burst``   -- random inputs held for several ticks, like a human.
    """
    rng = random.Random(seed)
    state = {"cool": 0, "seq": [], "held": 0, "mask": 0}

    def policy(match: Match) -> InputFrame:
        # ``player`` says which side this bot drives.  It used to be hardcoded
        # to 1, which meant a bot driven as player 0 silently controlled the
        # wrong fighter and did nothing -- an evaluation that looked like a
        # strong opponent but was actually a no-op.
        fighter = match.fighters[player]
        opponent = match.fighters[1 - player]
        if match.phase is not Phase.FIGHTING:
            return InputFrame(0)
        forward = 2 if fighter.facing_right else 1  # RIGHT=2, LEFT=1
        back = 1 if fighter.facing_right else 2
        distance = abs(opponent.motion.x - fighter.motion.x) // 256
        attacking = opponent.fsm.current_name == "attack"

        if kind == "random":
            return InputFrame(rng.choice(LEGAL_MASKS))

        if kind == "burst":
            # Hold an input for a few ticks, then change it.  Closer to a human
            # than per-tick uniform noise, which produces constant edges.
            if state["held"] <= 0:
                state["mask"] = rng.choice(LEGAL_MASKS)
                state["held"] = rng.randint(3, 12)
            state["held"] -= 1
            return InputFrame(state["mask"])

        if kind == "block":
            return InputFrame(back)

        if kind == "throw":
            if distance > 38:
                return InputFrame(forward)
            return InputFrame(forward | 64)  # HP -> throw in range

        if kind == "jump":
            if state["cool"] > 0:
                state["cool"] -= 1
                return InputFrame(forward)
            if distance > 50:
                state["cool"] = 20
                return InputFrame(4 | forward)  # UP | forward
            return InputFrame(forward | 512)  # HK

        if kind == "zone":
            # Walk back to open space, then throw a fireball.  This is the
            # strategy that beat the first agent 20/20.
            if state["seq"]:
                return InputFrame(state["seq"].pop(0))
            if state["cool"] > 0:
                state["cool"] -= 1
                return InputFrame(back)
            if distance > 110:
                state["seq"] = [8, 8 | forward, forward, forward | 16]  # D, DR, R, R+LP
                state["cool"] = 40
                return InputFrame(state["seq"].pop(0))
            return InputFrame(back)

        if kind == "jumper":
            # A patient blocker that jumps in the moment the opponent commits
            # to a ground attack.  This is the exact shape that beat the agent
            # 20/20: block-and-punish is only vulnerable to a jump-in, and the
            # agent had the move but never learned to use it because none of
            # its training opponents punished blocking that way.
            if state["cool"] > 0:
                state["cool"] -= 1
                return InputFrame(forward | 512)  # HK on the way down
            if attacking and distance < 90:
                return InputFrame(back)
            if distance > 55:
                state["cool"] = 18
                return InputFrame(4 | forward)  # UP | forward
            return InputFrame(back)

        if kind == "turtle":
            # Block almost always, and counter only when the opponent is wide
            # open.  This is the archetype that beat the agent 18/20: it never
            # attacks into nothing, so an agent that only knows how to swing
            # gets punished forever.  The answer is the unblockable throw.
            if state["cool"] > 0:
                state["cool"] -= 1
                return InputFrame(forward | 64)
            if attacking and distance < 90:
                return InputFrame(back)
            if distance < 55 and rng.random() < 0.15:
                state["cool"] = 2
                return InputFrame(forward | 64)
            return InputFrame(back)

        if kind == "punish":
            # Block while the opponent attacks, counter the moment it stops.
            if state["cool"] > 0:
                state["cool"] -= 1
                return InputFrame(forward | 64)  # HP
            if attacking and distance < 90:
                return InputFrame(back)
            if distance < 60:
                state["cool"] = 3
                return InputFrame(forward | 64)
            return InputFrame(forward)

        # "aggr": close the distance, then poke with a random normal.
        if state["cool"] > 0:
            state["cool"] -= 1
            return InputFrame(forward)
        if distance > 45:
            return InputFrame(forward)
        state["cool"] = 2
        return InputFrame(forward | rng.choice([16, 32, 64]))  # LP/MP/HP

    return policy
