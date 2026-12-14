"""Match rendering and HUD.

The renderer consumes only the engine interface and plain simulation data, so
it also runs against the headless engine in tests.  It is a pure observer: it
reads the match and never mutates it.
"""

from __future__ import annotations

from street_fighter_ii.collision.world import ATTACK, HURT, PROJECTILE, PUSH
from street_fighter_ii.core.fixed import floor_pixels
from street_fighter_ii.engine.base import Engine
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.match import Match, Phase
from street_fighter_ii.game.rules import (
    GROUND_Y,
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
    ROUNDS_TO_WIN,
)

WHITE = (240, 240, 240)
YELLOW = (255, 222, 60)
RED = (214, 48, 48)
BLUE = (70, 130, 240)
GREEN = (90, 220, 120)
DARK = (18, 18, 24)

DEBUG_COLOURS = {
    HURT: (80, 150, 255),
    ATTACK: (255, 70, 70),
    PUSH: (90, 230, 120),
    PROJECTILE: (255, 200, 60),
}


class MatchRenderer:
    def __init__(
        self, engine: Engine, assets: AssetCatalogue, *, debug: bool = False
    ) -> None:
        self.engine = engine
        self.assets = assets
        self.debug = debug
        self._shake = 0

    # -- public --------------------------------------------------------------
    def render(self, match: Match, *, paused: bool = False, message: str = "") -> None:
        engine = self.engine
        engine.begin_frame()
        if engine.has_image(self.assets.stage_image):
            engine.draw_image(
                self.assets.stage_image, (0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), (0, 0)
            )
        else:
            engine.draw_rect((0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), (40, 60, 90))
            engine.draw_rect(
                (0, GROUND_Y, LOGICAL_WIDTH, LOGICAL_HEIGHT - GROUND_Y), (120, 90, 60)
            )

        for projectile in match.alive_projectiles():
            centre_x = floor_pixels(projectile.x)
            centre_y = GROUND_Y - floor_pixels(projectile.height)
            width, height = (
                projectile.spec.half_width * 2,
                projectile.spec.half_height * 2,
            )
            travelled = centre_x - floor_pixels(projectile.previous_x)
            if abs(travelled) > width * 2:
                # The mini fireball covers most of a body per tick; a streak
                # keeps its single drawn position readable.
                left = min(centre_x, floor_pixels(projectile.previous_x))
                engine.draw_ellipse(
                    (
                        left - width // 2,
                        centre_y - height // 2,
                        abs(travelled) + width,
                        max(2, height),
                    ),
                    (185, 90, 25),
                )
            engine.draw_ellipse(
                (
                    centre_x - width // 2 - 3,
                    centre_y - height // 2 - 3,
                    width + 6,
                    height + 6,
                ),
                (250, 190, 60),
            )
            engine.draw_ellipse(
                (centre_x - width // 2, centre_y - height // 2, width, height),
                (255, 240, 150),
            )
            engine.draw_ellipse(
                (
                    centre_x - width // 4,
                    centre_y - height // 4,
                    width // 2,
                    height // 2,
                ),
                (255, 255, 255),
            )

        for fighter in match.fighters:
            self._draw_shadow(fighter)
        for fighter in match.fighters:
            self._draw_fighter(fighter)

        if self.debug:
            self._draw_debug(match)

        self._draw_hud(match)
        if message:
            # Small status line tucked under the ROUND label, not a full-screen
            # callout: it is diagnostic text, not a game event.
            self.engine.draw_text(
                message,
                (LOGICAL_WIDTH // 2, 42),
                size=8,
                color=(170, 190, 210),
                align="center",
            )
        if paused:
            self._banner([("PAUSED", 16, WHITE)], 92)
        engine.end_frame()

    # -- actors --------------------------------------------------------------
    def _draw_shadow(self, fighter) -> None:
        x = floor_pixels(fighter.motion.x)
        height = floor_pixels(fighter.motion.height)
        width = max(20, 44 - height // 4)
        self.engine.draw_ellipse((x - width // 2, GROUND_Y - 3, width, 6), (26, 22, 26))

    def _draw_fighter(self, fighter) -> None:
        frame = fighter.anim.frame
        feet_x = floor_pixels(fighter.motion.x)
        feet_y = GROUND_Y - floor_pixels(fighter.motion.height)
        alpha = (
            160
            if fighter.invulnerable and fighter.fsm.is_in("getup", "knockdown")
            else 255
        )
        self.assets.draw_sprite(frame, feet_x, feet_y, fighter.facing, alpha=alpha)

    # -- HUD -----------------------------------------------------------------
    def _draw_hud(self, match: Match) -> None:
        engine = self.engine
        engine.draw_rect((0, 0, LOGICAL_WIDTH, 52), DARK)
        self._health_bar(match, 0, 14, 152, reverse=False)
        self._health_bar(match, 1, 218, 152, reverse=True)

        timer = f"{match.round_seconds:02d}"
        engine.draw_text(timer, (192, 4), size=16, color=WHITE, align="center")
        engine.draw_text(
            f"ROUND {match.round_number}",
            (192, 30),
            size=8,
            color=YELLOW,
            align="center",
        )

        for index in range(ROUNDS_TO_WIN):
            for player, base in ((0, 14), (1, 370)):
                filled = index < match.wins[player]
                colour = YELLOW if filled else (70, 70, 80)
                x = base + index * 10 if player == 0 else base - index * 10 - 8
                engine.draw_rect((x, 44, 8, 6), colour)

        for fighter, x, align in (
            (match.fighters[0], 14, "left"),
            (match.fighters[1], 370, "right"),
        ):
            engine.draw_text(
                fighter.name.upper(),
                (x, 20),
                size=8,
                color=fighter.character.hud_colour,
                align=align,
            )

        if match.phase is Phase.COUNTDOWN:
            remaining = match.phase_timer
            text = "ROUND" if remaining > 60 else ("FIGHT!" if remaining > 20 else "")
            if text:
                self._message(text, 96, 16, YELLOW)
        elif match.phase is Phase.ROUND_OVER:
            winner = match.round_winner
            lines: list[tuple[str, int, tuple[int, int, int]]] = [
                ("K.O." if winner >= 0 else "DRAW", 16, RED)
            ]
            if winner >= 0:
                lines.append(
                    (f"{match.fighters[winner].name.upper()} WINS THE ROUND", 8, WHITE)
                )
            self._banner(lines, 62)
        elif match.phase is Phase.MATCH_OVER:
            winner = match.winner
            if winner >= 0:
                self._banner(
                    [
                        (f"{match.fighters[winner].name.upper()} WINS!", 16, YELLOW),
                        ("Esc to return to the menu", 8, WHITE),
                    ],
                    70,
                )

        self._draw_controls_hint(match)

    def _health_bar(
        self, match: Match, player: int, x: int, width: int, *, reverse: bool
    ) -> None:
        engine = self.engine
        fighter = match.fighters[player]
        engine.draw_rect((x, 6, width, 12), (90, 20, 24))
        filled = int(width * fighter.health_ratio)
        if filled > 0:
            fill_x = x + width - filled if reverse else x
            engine.draw_rect((fill_x, 6, filled, 12), YELLOW)
        engine.draw_rect((x, 6, width, 12), (250, 250, 250), width=1)
        dizzy = fighter.health.dizzy / 120.0
        if dizzy > 0.02:
            bar_width = int(width * min(1.0, dizzy))
            dizzy_x = x + width - bar_width if reverse else x
            engine.draw_rect((dizzy_x, 20, bar_width, 3), (255, 140, 60))

    def _message(
        self,
        text: str,
        y: int,
        size: int,
        colour: tuple[int, int, int],
        *,
        panel: bool = False,
    ) -> None:
        """Centred callout; ``panel`` adds a backing bar so it stays readable
        over the fighters and stage."""
        if panel:
            text_w, text_h = self.engine.measure_text(text, size=size)
            width = min(LOGICAL_WIDTH - 16, text_w + 20)
            self.engine.draw_rect(
                ((LOGICAL_WIDTH - width) // 2, y - 3, width, text_h + 6),
                (10, 10, 16),
            )
        self.engine.draw_text(
            text, (LOGICAL_WIDTH // 2, y), size=size, color=colour, align="center"
        )

    def _banner(
        self,
        lines: list[tuple[str, int, tuple[int, int, int]]],
        top: int,
    ) -> None:
        """One dark panel holding several centred lines, sized to the widest."""
        if not lines:
            return
        measured = [
            (text, size, colour, *self.engine.measure_text(text, size=size))
            for text, size, colour in lines
        ]
        padding = 8
        gap = 4
        width = min(LOGICAL_WIDTH - 16, max(item[3] for item in measured) + padding * 2)
        height = (
            sum(item[4] for item in measured) + gap * (len(measured) - 1) + padding * 2
        )
        left = (LOGICAL_WIDTH - width) // 2
        self.engine.draw_rect((left, top, width, height), (10, 10, 16))
        self.engine.draw_rect((left, top, width, height), (70, 70, 90), width=1)
        y = top + padding
        for text, size, colour, _text_w, text_h in measured:
            self.engine.draw_text(
                text, (LOGICAL_WIDTH // 2, y), size=size, color=colour, align="center"
            )
            y += text_h + gap

    def _draw_controls_hint(self, match: Match) -> None:
        if match.phase is not Phase.FIGHTING:
            return
        self.engine.draw_text(
            "ESC menu - F1 boxes - F/H fireball",
            (LOGICAL_WIDTH // 2, LOGICAL_HEIGHT - 12),
            size=8,
            color=(200, 200, 200),
            align="center",
        )

    # -- debug ---------------------------------------------------------------
    def _draw_debug(self, match: Match) -> None:
        for collider in match.world.colliders:
            colour = DEBUG_COLOURS.get(collider.kind, (255, 255, 0))
            min_x, min_y, max_x, max_y = collider.shape.bounds
            self.engine.draw_rect(
                (int(min_x), int(min_y), int(max_x - min_x), int(max_y - min_y)),
                colour,
                width=1,
            )
        for projectile in match.alive_projectiles():
            centre_x = floor_pixels(projectile.x)
            centre_y = GROUND_Y - floor_pixels(projectile.height)
            self.engine.draw_text(
                "•",
                (centre_x, centre_y - 10),
                size=16,
                color=(255, 255, 0),
                align="center",
            )
        for fighter in match.fighters:
            feet_x = floor_pixels(fighter.motion.x)
            feet_y = GROUND_Y - floor_pixels(fighter.motion.height)
            label = f"{fighter.fsm.current_name}"
            if fighter.move is not None:
                label += f":{fighter.move.id}:{fighter.move_tick}"
            self.engine.draw_text(
                label,
                (feet_x, feet_y - 120),
                size=8,
                color=(255, 255, 0),
                align="center",
            )
