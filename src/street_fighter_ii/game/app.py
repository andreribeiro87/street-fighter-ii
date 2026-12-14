"""Application shell: scenes, menu flow and match presentation.

The app is a thin coordinator over the engine abstraction and the simulation.
Scenes implement ``handle_event`` / ``tick`` / ``render``; the game loop calls
``tick`` at a fixed rate and ``render`` once per frame.  Menu copy is Portuguese,
in-game arcade callouts (ROUND/FIGHT/K.O.) stay as they appear in the original.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from street_fighter_ii.controllers.base import (
    Controller,
    FighterView,
    KeyboardController,
    KeyboardState,
    Observation,
)
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.engine.base import Engine, InputEvent
from street_fighter_ii.engine.loop import GameLoop
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.audio import CHARACTER_COUNTRY, MatchAudio
from street_fighter_ii.game.match import Match, Phase
from street_fighter_ii.game.render import MatchRenderer
from street_fighter_ii.game.rules import (
    DEFAULT_MULTICAST_GROUP,
    DEFAULT_MULTICAST_PORT,
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
    TICKS_PER_SECOND,
)

WHITE = (240, 240, 240)
YELLOW = (255, 222, 60)
GREY = (150, 150, 160)
DARK = (16, 16, 22)
VOLUME_STEP = 0.1


@dataclass
class AppConfig:
    mode: str = "cpu"  # cpu | local | network | model | pixels
    checkpoint: str = "models/policy.pt"
    pixel_checkpoint: str = "models/pixel-policy.pt"
    difficulty: str = "medium"
    scale: int = 3
    debug: bool = False
    group: str = DEFAULT_MULTICAST_GROUP
    port: int = DEFAULT_MULTICAST_PORT
    interface: str = ""
    player_name: str = ""


def observe(match: Match, index: int) -> Observation:
    own = match.fighters[index]
    opponent = match.fighters[1 - index]
    return Observation(
        own=FighterView(
            x=own.motion.x,
            height=own.motion.height,
            health=own.health.current,
            state=own.fsm.current_name,
            facing=own.facing,
            move_id=own.move.id if own.move else "",
            crouching=own.crouching,
        ),
        opponent=FighterView(
            x=opponent.motion.x,
            height=opponent.motion.height,
            health=opponent.health.current,
            state=opponent.fsm.current_name,
            facing=opponent.facing,
            move_id=opponent.move.id if opponent.move else "",
            crouching=opponent.crouching,
        ),
        distance=abs(opponent.motion.x - own.motion.x) // 256,
        tick=match.tick,
        phase=match.phase.value,
    )


class MatchDriver(Protocol):
    """Something that advances a match: local controllers or a network session."""

    @property
    def simulates(self) -> bool: ...

    def advance(self, match: Match) -> None: ...

    def status(self) -> str: ...

    def close(self) -> None: ...


class LocalDriver:
    """Keyboard (and optionally CPU) controllers for an offline match."""

    simulates = True

    def __init__(self, first: Controller, second: Controller) -> None:
        self.controllers = (first, second)

    def advance(self, match: Match) -> None:
        first = self.controllers[0].choose_input(observe(match, 0))
        second = self.controllers[1].choose_input(observe(match, 1))
        match.step(first, second)

    def status(self) -> str:
        return ""

    def close(self) -> None:
        pass


class Scene:
    def __init__(self, app: App) -> None:
        self.app = app

    def enter(self) -> None:
        pass

    def exit(self) -> None:
        pass

    def handle_event(self, event: InputEvent) -> None:
        pass

    def tick(self) -> None:
        pass

    def render(self) -> None:
        pass


class App:
    def __init__(
        self, engine: Engine, assets: AssetCatalogue, config: AppConfig
    ) -> None:
        self.engine = engine
        self.assets = assets
        self.config = config
        self.scene: Scene | None = None
        self.running = True
        self.focused = True
        self._pending_scene: Scene | None = None
        self.loop = GameLoop(
            engine,
            TICKS_PER_SECOND,
            update=self._update,
            render=self._render,
        )

    # -- scene management ----------------------------------------------------
    def set_scene(self, scene: Scene) -> None:
        self._pending_scene = scene

    def _apply_pending(self) -> None:
        if self._pending_scene is None:
            return
        if self.scene is not None:
            self.scene.exit()
        self.scene = self._pending_scene
        self._pending_scene = None
        self.scene.enter()

    # -- loop callbacks ------------------------------------------------------
    def _update(self) -> bool:
        self._apply_pending()
        if self.scene is not None:
            self.scene.tick()
        return self.running

    def _render(self) -> None:
        for event in self.engine.poll_events():
            self._handle_event(event)
        self._apply_pending()
        if self.scene is not None:
            self.scene.render()

    def _handle_event(self, event: InputEvent) -> None:
        if event.kind == "quit":
            self.running = False
            return
        if event.kind == "focus_lost":
            self.focused = False
        elif event.kind == "focus_gained":
            self.focused = True
        if self.scene is not None:
            self.scene.handle_event(event)

    def run(self, max_ticks: int | None = None) -> int:
        self.set_scene(TitleScene(self))
        self._apply_pending()
        try:
            if self.engine.hosts_loop:
                # Retained-mode backends (Bevy/winit) own the platform event
                # loop on the main thread; hand them a per-frame callback
                # instead of running the shared while-loop, which would fight
                # winit for the event loop.
                self.engine.run_host(self._host_frame)
                return 0
            return self.loop.run(max_ticks=max_ticks)
        finally:
            if isinstance(self.scene, FightScene):
                self.scene.exit()

    def _host_frame(self, delta: float) -> bool:
        """One backend-driven frame: fixed-step simulation then render.

        Mirrors a single iteration of :meth:`GameLoop.run`, with elapsed time
        supplied by the backend (Bevy's ``Time`` resource) instead of the
        engine clock.  Returning ``False`` asks the backend to exit.
        """
        loop = self.loop
        if loop.stopped or not self.running:
            return False
        loop.advance(delta)
        if loop.stopped or not self.running:
            return False
        self._render()
        return not loop.stopped and self.running


# -- scenes -------------------------------------------------------------------
class MenuScene(Scene):
    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.index = 0
        self.options: list[str] = []

    def move(self, delta: int) -> None:
        if not self.options:
            return
        self.index = (self.index + delta) % len(self.options)

    def handle_event(self, event: InputEvent) -> None:
        if event.kind != "key_down":
            return
        if event.key in {"w", "up"}:
            self.move(-1)
        elif event.key in {"s", "down"}:
            self.move(1)
        elif event.key in {"enter", "space"}:
            self.activate(self.index)

    def activate(self, index: int) -> None:
        pass


class TitleScene(MenuScene):
    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.options = [
            "1 player vs AI",
            "1 player vs CPU",
            "2 players (same keyboard)",
            "Multiplayer on local network",
            "Settings",
            "Quit",
        ]

    def enter(self) -> None:
        self.app.assets.audio.music("music.title")

    def activate(self, index: int) -> None:
        # Indices must match ``self.options`` exactly:
        #   0 AI, 1 scripted CPU, 2 two players, 3 network, 4 settings, 5 quit.
        # They drifted once already -- Settings was inserted at 4 and every
        # branch above it kept its old number, so "Quit" quit nothing and
        # "Network" opened Settings.
        config = self.app.config
        if index == 5:
            self.app.running = False
            return
        if index == 4:
            self.app.set_scene(SettingsScene(self.app))
            return
        if index == 3:
            from street_fighter_ii.network.lobby import LobbyScene

            config.mode = "network"
            self.app.set_scene(LobbyScene(self.app))
            return
        # ``--mode model`` used to be silently overwritten here, which meant a
        # player who launched with the flag fought the scripted CPU anyway.
        if index == 0:
            # Keep whatever mode the CLI asked for, unless it asked for the
            # pixel policy, in which case that is what gets built.
            config.mode = "pixels" if config.mode == "pixels" else "model"
        else:
            config.mode = "cpu" if index == 1 else "local"
        self.app.set_scene(CharacterSelectScene(self.app))

    def render(self) -> None:
        engine = self.app.engine
        engine.begin_frame()
        engine.draw_rect((0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), (10, 12, 18))
        if engine.has_image("title"):
            # The rip is a collage: keep it as a dim backdrop, not as the menu.
            engine.draw_image(
                "title",
                (0, 0, 1080, 528),
                (0, 0),
                scale_to=(LOGICAL_WIDTH, 188),
                alpha=60,
            )
        engine.draw_rect((24, 16, LOGICAL_WIDTH - 48, 40), (12, 14, 22))
        engine.draw_text(
            "STREET FIGHTER II",
            (LOGICAL_WIDTH // 2, 28),
            size=16,
            color=YELLOW,
            align="center",
        )
        engine.draw_rect((48, 72, LOGICAL_WIDTH - 96, 116), (12, 14, 22))
        for index, option in enumerate(self.options):
            colour = YELLOW if index == self.index else WHITE
            prefix = "> " if index == self.index else "  "
            engine.draw_text(
                prefix + option,
                (LOGICAL_WIDTH // 2, 80 + index * 18),
                size=8,
                color=colour,
                align="center",
            )
        engine.draw_text(
            "W/S or arrows to choose - Enter to confirm",
            (LOGICAL_WIDTH // 2, LOGICAL_HEIGHT - 14),
            size=4,
            color=GREY,
            align="center",
        )
        engine.end_frame()


#: AI model choices in Settings/title terms, mapped to config modes.
AI_MODELS = (("State (MLP)", "model"), ("Pixel (CNN)", "pixels"))


class SettingsScene(MenuScene):
    """Audio volumes, AI difficulty/model, adjusted live; session-only."""

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.options = [
            "Music volume",
            "Sound effects",
            "AI difficulty",
            "AI model",
            "Back",
        ]

    def enter(self) -> None:
        self.app.assets.audio.music("music.title")

    def handle_event(self, event: InputEvent) -> None:
        if event.kind != "key_down":
            return
        if event.key in {"w", "up"}:
            self.move(-1)
        elif event.key in {"s", "down"}:
            self.move(1)
        elif event.key in {"a", "left"}:
            self.adjust(-VOLUME_STEP)
        elif event.key in {"d", "right"}:
            self.adjust(VOLUME_STEP)
        elif event.key in {"enter", "space"}:
            self.activate(self.index)
        elif event.key == "escape":
            self.app.set_scene(TitleScene(self.app))

    def adjust(self, delta: float) -> None:
        audio = self.app.assets.audio
        if self.index == 0:
            audio.set_music_volume(audio.music_volume + delta)
        elif self.index == 1:
            audio.set_sfx_volume(audio.sfx_volume + delta)
        elif self.index == 2:
            from street_fighter_ii.ai.difficulty import cycle

            step = 1 if delta > 0 else -1
            self.app.config.difficulty = cycle(self.app.config.difficulty, step)
        elif self.index == 3:
            modes = [mode for _, mode in AI_MODELS]
            current = self.app.config.mode if self.app.config.mode in modes else "model"
            step = 1 if delta > 0 else -1
            self.app.config.mode = modes[(modes.index(current) + step) % len(modes)]

    def activate(self, index: int) -> None:
        if index == 4:
            self.app.set_scene(TitleScene(self.app))

    def render(self) -> None:
        engine = self.app.engine
        audio = self.app.assets.audio
        model_label = next(
            (label for label, mode in AI_MODELS if mode == self.app.config.mode),
            "State (MLP)",
        )
        values = (
            f"{round(audio.music_volume * 100)}%",
            f"{round(audio.sfx_volume * 100)}%",
            self.app.config.difficulty,
            model_label,
            "",
        )
        engine.begin_frame()
        engine.draw_rect((0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), (10, 12, 18))
        engine.draw_rect((24, 16, LOGICAL_WIDTH - 48, 40), (12, 14, 22))
        engine.draw_text(
            "SETTINGS",
            (LOGICAL_WIDTH // 2, 28),
            size=16,
            color=YELLOW,
            align="center",
        )
        # Panel sized to the rows plus padding, so every option (and its
        # value) sits inside the background instead of overflowing it.
        row_h = 18
        panel_top = 76
        panel_h = len(self.options) * row_h + 16
        engine.draw_rect((36, panel_top, LOGICAL_WIDTH - 72, panel_h), (12, 14, 22))
        for index, option in enumerate(self.options):
            selected = index == self.index
            prefix = "> " if selected else "  "
            y = panel_top + 8 + index * row_h
            engine.draw_text(
                prefix + option,
                (52, y),
                size=8,
                color=YELLOW if selected else WHITE,
            )
            if values[index]:
                engine.draw_text(
                    values[index],
                    (LOGICAL_WIDTH - 52, y),
                    size=8,
                    color=YELLOW if selected else WHITE,
                    align="right",
                )
        engine.draw_text(
            "W/S choose - A/D adjust - Esc back",
            (LOGICAL_WIDTH // 2, LOGICAL_HEIGHT - 14),
            size=8,
            color=GREY,
            align="center",
        )
        engine.end_frame()


class CharacterSelectScene(Scene):
    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.pick = 0
        self.keys = list(self.app.assets.characters.keys())

    def enter(self) -> None:
        self.app.assets.audio.music("music.select")
        self._announce_country()

    def handle_event(self, event: InputEvent) -> None:
        if event.kind != "key_down":
            return
        if event.key in {"a", "left"}:
            self.pick = (self.pick - 1) % len(self.keys)
            self._announce_country()
        elif event.key in {"d", "right"}:
            self.pick = (self.pick + 1) % len(self.keys)
            self._announce_country()
        elif event.key in {"enter", "space"}:
            self.start_fight(self.keys[self.pick])
        elif event.key == "escape":
            self.app.set_scene(TitleScene(self.app))

    def _announce_country(self) -> None:
        self.app.assets.audio.play(CHARACTER_COUNTRY.get(self.keys[self.pick], ""))

    def start_fight(self, first_key: str) -> None:
        characters = self.app.assets.characters
        second_key = "ken" if first_key == "ryu" else "ryu"
        self.app.set_scene(
            FightScene(self.app, characters[first_key], characters[second_key])
        )

    def render(self) -> None:
        engine = self.app.engine
        engine.begin_frame()
        engine.draw_rect((0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), (28, 32, 48))
        engine.draw_text(
            "CHOOSE YOUR FIGHTER",
            (LOGICAL_WIDTH // 2, 12),
            size=16,
            color=YELLOW,
            align="center",
        )
        portrait_y = 48
        for index, key in enumerate(self.keys):
            character = self.app.assets.characters[key]
            x = 45 + index * 170
            selected = index == self.pick
            box = (x - 8, portrait_y - 6, 140, 140)
            engine.draw_rect(
                box, YELLOW if selected else (70, 74, 92), width=2 if selected else 1
            )
            engine.draw_image(
                character.portrait.image,
                character.portrait.source,
                (x, portrait_y),
                scale_to=(128, 112),
            )
            engine.draw_text(
                character.name.upper(),
                (x + 60, portrait_y + 116),
                size=8,
                color=WHITE if selected else GREY,
                align="center",
            )
        engine.draw_text(
            "A/D or arrows - Enter - Esc",
            (LOGICAL_WIDTH // 2, LOGICAL_HEIGHT - 14),
            size=8,
            color=GREY,
            align="center",
        )
        engine.end_frame()


class FightScene(Scene):
    def __init__(
        self,
        app: App,
        first,
        second,
        *,
        driver: MatchDriver | None = None,
        role: str = "local",
        match: Match | None = None,
    ) -> None:
        super().__init__(app)
        # A network driver owns its own keyboard state (it was built before this
        # scene existed), so adopt it instead of creating a second one that
        # would receive the events while the driver read an empty one.
        self.keyboard = getattr(driver, "keyboard", None) or KeyboardState()
        self.match = match or Match(first, second)
        self.role = role
        self.driver: MatchDriver = driver or self._build_local_driver()
        self.renderer = MatchRenderer(app.engine, app.assets, debug=app.config.debug)
        self.match_audio = MatchAudio(
            app.assets.audio, perspective=getattr(self.driver, "player", 0)
        )
        self.paused = False
        self.show_debug = app.config.debug
        self.status = ""

    def _build_local_driver(self) -> MatchDriver:
        config = self.app.config
        # A one-player match has no second keyboard user, so accept both the
        # WASD and arrow layouts for the human. Keep them separate in local
        # two-player sessions, where the arrows belong to fighter two.
        single_player = config.mode in {"cpu", "model", "pixels"}
        first: Controller = KeyboardController(self.keyboard, 0, solo=single_player)
        if config.mode == "model":
            # The learned policy.  Imported lazily so the game still runs on a
            # machine without torch or without a trained checkpoint.
            from street_fighter_ii.ai.controller import PolicyController

            second: Controller = PolicyController(
                self.match,
                player=1,
                checkpoint=config.checkpoint,
                difficulty=config.difficulty,
            )
        elif config.mode == "pixels":
            # The pixel policy: same game, but it only sees rendered frames.
            from street_fighter_ii.ai.pixel_controller import PixelPolicyController

            second: Controller = PixelPolicyController(
                self.match,
                player=1,
                checkpoint=config.pixel_checkpoint,
                difficulty=config.difficulty,
            )
        elif config.mode == "cpu":
            second: Controller = CpuController(
                difficulty=config.difficulty, seed=self.match.seed
            )
        else:
            second = KeyboardController(self.keyboard, 1)
        return LocalDriver(first, second)

    def enter(self) -> None:
        self.match_audio.sync(self.match)

    def exit(self) -> None:
        self.driver.close()
        self.match_audio.stop()

    def handle_event(self, event: InputEvent) -> None:
        # A network match must never pause: pausing stops poll(), which looks
        # like peer silence and trips the disconnect timeout. Keyed off the
        # scene's role rather than config.mode, which menus can get wrong.
        if event.kind == "focus_lost" and self.role != "network":
            self.paused = True
        elif event.kind == "focus_gained":
            self.paused = False
        if event.kind != "key_down":
            self.keyboard.handle(event)
            return
        self.keyboard.handle(event)
        if event.key == "escape":
            from street_fighter_ii.network.lobby import LobbyScene

            if self.role == "network":
                self.driver.close()
                self.app.set_scene(LobbyScene(self.app))
            else:
                self.app.set_scene(TitleScene(self.app))
        elif event.key == "f1":
            self.show_debug = not self.show_debug
            self.renderer.debug = self.show_debug
        elif event.key == "p" and self.role != "network":
            self.paused = not self.paused

    def tick(self) -> None:
        if self.paused and self.role != "network":
            self.keyboard.consume_latch()
            return
        self.driver.advance(self.match)
        self.keyboard.consume_latch()
        self.match_audio.sync(self.match)
        self.status = self.driver.status()
        if self.match.phase is Phase.MATCH_OVER and self.match.phase_timer <= 0:
            self.app.set_scene(
                ResultsScene(
                    self.app,
                    self.match,
                    self.role,
                    perspective=self.match_audio.perspective,
                )
            )

    def render(self) -> None:
        self.renderer.render(self.match, paused=self.paused, message=self.status)


class ResultsScene(Scene):
    def __init__(
        self, app: App, match: Match, role: str, *, perspective: int = 0
    ) -> None:
        super().__init__(app)
        self.match = match
        self.role = role
        self.perspective = perspective

    def enter(self) -> None:
        audio = self.app.assets.audio
        if self.match.winner < 0:
            audio.stop_music()
        elif self.match.winner == self.perspective:
            audio.music("music.victory", loop=False)
        else:
            audio.music("music.game_over", loop=False)

    def handle_event(self, event: InputEvent) -> None:
        if event.kind == "key_down" and event.key in {"enter", "space", "escape"}:
            if self.role == "network":
                from street_fighter_ii.network.lobby import LobbyScene

                self.app.set_scene(LobbyScene(self.app))
            else:
                self.app.set_scene(TitleScene(self.app))

    def render(self) -> None:
        engine = self.app.engine
        engine.begin_frame()
        engine.draw_rect((0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), DARK)
        winner = self.match.winner
        if winner >= 0:
            name = self.match.fighters[winner].name
            engine.draw_text(
                f"{name} WINS!",
                (LOGICAL_WIDTH // 2, 84),
                size=16,
                color=YELLOW,
                align="center",
            )
        else:
            engine.draw_text(
                "DRAW",
                (LOGICAL_WIDTH // 2, 84),
                size=16,
                color=YELLOW,
                align="center",
            )
        engine.draw_text(
            f"Rounds: {self.match.wins[0]} - {self.match.wins[1]}",
            (LOGICAL_WIDTH // 2, 116),
            size=8,
            color=WHITE,
            align="center",
        )
        engine.draw_text(
            "Enter to return to the menu",
            (LOGICAL_WIDTH // 2, 168),
            size=8,
            color=GREY,
            align="center",
        )
        engine.end_frame()
