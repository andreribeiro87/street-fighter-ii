"""Scripted CPU opponent.

The CPU is an ordinary controller: it reads a read-only observation and emits
the same input frames a person would, including explicit special-move motions.
It cannot change damage, teleport or read future inputs, so removing this module
leaves gameplay untouched.

Difficulty only changes reaction delay, decision cadence and how often the CPU
chooses to guard or attack.
"""

from __future__ import annotations

import random

from street_fighter_ii.controllers.base import Controller, Observation
from street_fighter_ii.core.input import Button, InputFrame

#: Motion scripts are emitted one frame per tick, exactly like a pad input.
MOTIONS: dict[str, tuple[tuple[Button, ...], ...]] = {
    "hadouken": (
        (Button.DOWN,),
        (Button.DOWN, Button.RIGHT),
        (Button.RIGHT,),
        (Button.RIGHT, Button.LP),
    ),
    "shoryuken": (
        (Button.RIGHT,),
        (Button.DOWN,),
        (Button.DOWN, Button.RIGHT),
        (Button.RIGHT, Button.HP),
    ),
    "tatsumaki": (
        (Button.DOWN,),
        (Button.DOWN, Button.LEFT),
        (Button.LEFT,),
        (Button.LEFT, Button.MK),
    ),
}

DIFFICULTY = {
    "facil": {"reaction": 12, "cadence": 14, "guard": 0.35, "special": 0.15},
    "normal": {"reaction": 7, "cadence": 9, "guard": 0.6, "special": 0.3},
    "dificil": {"reaction": 3, "cadence": 5, "guard": 0.85, "special": 0.5},
}


class CpuController(Controller):
    def __init__(self, difficulty: str = "normal", seed: int = 0) -> None:
        settings = DIFFICULTY.get(difficulty, DIFFICULTY["normal"])
        self.reaction = int(settings["reaction"])
        self.cadence = int(settings["cadence"])
        self.guard_chance = float(settings["guard"])
        self.special_chance = float(settings["special"])
        self.random = random.Random(seed)
        self._history: list[Observation] = []
        self._decision_timer = 0
        self._motion: list[tuple[Button, ...]] = []
        self._held: set[Button] = set()
        self._facing = 1

    # -- controller API ------------------------------------------------------
    def choose_input(self, observation: Observation) -> InputFrame:
        delayed = self._delayed(observation)
        if self._motion:
            buttons = self._motion.pop(0)
            return InputFrame(_mask(buttons))
        if self._decision_timer > 0:
            self._decision_timer -= 1
            return InputFrame(_mask(self._held))

        self._decide(delayed)
        self._decision_timer = self.cadence
        if self._motion:
            buttons = self._motion.pop(0)
            return InputFrame(_mask(buttons))
        return InputFrame(_mask(self._held))

    def _delayed(self, observation: Observation) -> Observation:
        self._history.append(observation)
        if len(self._history) > 32:
            del self._history[: len(self._history) - 32]
        index = max(0, len(self._history) - 1 - self.reaction)
        return self._history[index]

    # -- policy --------------------------------------------------------------
    def _decide(self, observation: Observation) -> None:
        self._held = set()
        own = observation.own
        self._facing = own.facing
        distance = observation.distance
        towards = Button.RIGHT if own.facing >= 0 else Button.LEFT
        away = Button.LEFT if own.facing >= 0 else Button.RIGHT

        if (
            observation.opponent_is_attacking
            and distance < 70
            and self.random.random() < self.guard_chance
        ):
            self._held.add(away)
            if self.random.random() < 0.4:
                self._held.add(Button.DOWN)
            return
        if (
            observation.opponent_airborne
            and distance < 60
            and self.random.random() < self.special_chance
        ):
            self._start_motion("shoryuken")
            return

        if distance > 110:
            if self.random.random() < self.special_chance:
                self._start_motion("hadouken")
            else:
                self._held.add(towards)
            return
        if distance > 55:
            roll = self.random.random()
            if roll < self.special_chance:
                self._start_motion("hadouken")
            elif roll < self.special_chance + 0.25:
                self._held.add(Button.UP)
                self._held.add(towards)
            else:
                self._held.add(towards)
            return
        # In range: attack, with an occasional throw or retreat.
        roll = self.random.random()
        if roll < 0.12:
            self._held.add(away)
            return
        if roll < 0.2:
            self._start_motion("tatsumaki")
            return
        if roll < 0.32:
            self._held.update({towards, Button.MP})
            return
        if roll < 0.5 and self.special_chance > 0.2:
            self._start_motion("shoryuken")
            return
        attack = self.random.choice(
            [Button.LP, Button.MP, Button.HP, Button.LK, Button.MK, Button.HK]
        )
        if self.random.random() < 0.35:
            self._held.add(Button.DOWN)
        self._held.add(attack)

    def _start_motion(self, name: str) -> None:
        """Mirror the authored motion to whichever way the CPU is facing."""
        mirror = {Button.RIGHT: Button.LEFT, Button.LEFT: Button.RIGHT}
        script = []
        for step in MOTIONS[name]:
            if self._facing < 0:
                step = tuple(mirror.get(button, button) for button in step)
            script.append(step)
        self._motion = script
        self._held = set()


def _mask(buttons: set[Button] | tuple[Button, ...]) -> int:
    mask = 0
    for button in buttons:
        mask |= int(button)
    return mask
