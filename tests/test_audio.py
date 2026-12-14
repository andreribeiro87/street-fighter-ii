"""Audio wiring: cue loading, state music, announcer calls and fighter voices."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from street_fighter_ii.engine.base import InputEvent
from street_fighter_ii.engine.headless import HeadlessEngine
from street_fighter_ii.game.app import (
    VOLUME_STEP,
    App,
    AppConfig,
    CharacterSelectScene,
    FightScene,
    ResultsScene,
    SettingsScene,
    TitleScene,
)
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.audio import MOVE_VOICES, AudioDirector, MatchAudio
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase
from street_fighter_ii.game.rules import (
    COUNTDOWN_TICKS,
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
)


def _engine() -> HeadlessEngine:
    engine = HeadlessEngine()
    engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
    return engine


def _cues(engine: HeadlessEngine) -> list[str]:
    return [cue for cue, _volume in engine.sound_plays]


def _fighter(
    *, move: str = "", state: str = "grounded", ratio: float = 1.0, key: str = "ryu"
) -> SimpleNamespace:
    return SimpleNamespace(
        move=SimpleNamespace(id=move) if move else None,
        fsm=SimpleNamespace(current_name=state),
        health_ratio=ratio,
        character=SimpleNamespace(key=key),
    )


def _match(
    phase: Phase,
    *,
    fighters: list[SimpleNamespace] | None = None,
    wins: tuple[int, int] = (0, 0),
    round_winner: int = -1,
    round_number: int = 1,
) -> Match:
    return cast(
        "Match",
        SimpleNamespace(
            phase=phase,
            fighters=fighters or [_fighter(key="ryu"), _fighter(key="ken")],
            wins=list(wins),
            rounds_to_win=2,
            round_winner=round_winner,
            round_number=round_number,
        ),
    )


class AudioDirectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _engine()
        self.audio = AudioDirector(self.engine)
        self.audio.load()

    def test_supplied_files_register_as_cues(self) -> None:
        self.assertIn("announcer.fight", self.engine.sounds)
        self.assertIn("announcer.1", self.engine.sounds)
        self.assertIn("voice.hadouken", self.engine.sounds)
        self.assertIn("music.ryu", self.audio.music_files)
        self.assertIn("music.title", self.audio.music_files)

    def test_unknown_cue_is_silent(self) -> None:
        self.audio.play("announcer.does-not-exist")
        self.assertEqual(self.engine.sound_plays, [])

    def test_music_switches_only_when_the_cue_changes(self) -> None:
        self.audio.music("music.title")
        self.audio.music("music.title")
        self.audio.music("music.select")
        self.assertEqual(
            self.engine.music_plays,
            [("music.title", True), ("music.select", True)],
        )
        self.assertEqual(self.engine.music, "music.select")

    def test_music_volume_updates_the_playing_track(self) -> None:
        self.audio.music("music.title")
        self.audio.set_music_volume(0.2)
        self.assertAlmostEqual(self.audio.music_volume, 0.2)
        self.assertAlmostEqual(self.engine.music_volume, 0.2)
        self.assertEqual(self.engine.music, "music.title")

    def test_volumes_clamp_to_the_valid_range(self) -> None:
        self.audio.set_music_volume(4.0)
        self.audio.set_sfx_volume(-2.0)
        self.assertAlmostEqual(self.audio.music_volume, 1.0)
        self.assertAlmostEqual(self.audio.sfx_volume, 0.0)

    def test_a_missing_sound_tree_is_silent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = AudioDirector(self.engine, Path(directory))
            audio.load()
            audio.music("music.title")
            audio.play("announcer.fight")
        self.assertEqual(self.engine.sound_plays, [])
        self.assertEqual(self.engine.music_plays, [])
        self.assertIsNone(self.engine.music)


class MatchAudioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _engine()
        self.audio = AudioDirector(self.engine)
        self.audio.load()

    def test_round_one_plays_round_then_one_over_the_intro(self) -> None:
        MatchAudio(self.audio).sync(_match(Phase.COUNTDOWN))
        self.assertEqual(_cues(self.engine), ["announcer.round", "announcer.1"])
        self.assertEqual(self.engine.music_plays[-1], ("music.round_start", False))

    def test_round_two_plays_round_then_two_and_is_not_final(self) -> None:
        MatchAudio(self.audio).sync(
            _match(Phase.COUNTDOWN, wins=(1, 0), round_number=2)
        )
        self.assertEqual(_cues(self.engine), ["announcer.round", "announcer.2"])

    def test_only_the_deciding_third_round_is_announced_as_final(self) -> None:
        MatchAudio(self.audio).sync(
            _match(Phase.COUNTDOWN, wins=(1, 1), round_number=3)
        )
        self.assertEqual(_cues(self.engine), ["announcer.final"])

    def test_fight_call_and_fighter_theme_follow_the_countdown(self) -> None:
        match = _match(Phase.COUNTDOWN)
        speaker = MatchAudio(self.audio)
        speaker.sync(match)
        match.phase = Phase.FIGHTING
        speaker.sync(match)
        self.assertIn("announcer.fight", _cues(self.engine))
        self.assertEqual(self.engine.music, "music.ryu")

    def test_round_result_call_follows_the_local_player(self) -> None:
        winner = _fighter(ratio=0.4)
        loser = _fighter(key="ken")
        MatchAudio(self.audio).sync(
            _match(Phase.ROUND_OVER, fighters=[winner, loser], round_winner=0)
        )
        self.assertEqual(_cues(self.engine), ["announcer.you", "announcer.win"])
        self.assertEqual(self.engine.music_plays[-1], ("music.round_end", False))

        self.engine.sound_plays.clear()
        MatchAudio(self.audio, perspective=1).sync(
            _match(Phase.ROUND_OVER, fighters=[winner, loser], round_winner=0)
        )
        self.assertEqual(_cues(self.engine), ["announcer.you", "announcer.lose"])

    def test_a_flawless_round_is_announced_as_perfect(self) -> None:
        MatchAudio(self.audio).sync(
            _match(
                Phase.ROUND_OVER,
                fighters=[_fighter(ratio=1.0), _fighter(key="ken", ratio=0.1)],
                round_winner=0,
            )
        )
        self.assertIn("announcer.perfect", _cues(self.engine))
        self.assertNotIn("announcer.you", _cues(self.engine))

    def test_move_and_ko_voices_fire_once_per_edge(self) -> None:
        ryu = _fighter()
        ken = _fighter(key="ken")
        match = _match(Phase.FIGHTING, fighters=[ryu, ken])
        speaker = MatchAudio(self.audio)
        speaker.sync(match)

        ryu.move = SimpleNamespace(id="hadouken")
        speaker.sync(match)
        speaker.sync(match)
        self.assertEqual(_cues(self.engine).count("voice.hadouken"), 1)

        ken.fsm.current_name = "ko"
        speaker.sync(match)
        speaker.sync(match)
        self.assertEqual(_cues(self.engine).count("voice.ko"), 1)

    def test_every_special_move_has_a_voice(self) -> None:
        for move_id in ("hadouken", "mini_hadouken", "shoryuken", "tatsumaki"):
            self.assertIn(move_id, MOVE_VOICES)

    def test_the_mini_fireball_plays_the_hadouken_voice(self) -> None:
        ryu = _fighter()
        match = _match(Phase.FIGHTING, fighters=[ryu, _fighter(key="ken")])
        speaker = MatchAudio(self.audio)
        speaker.sync(match)
        ryu.move = SimpleNamespace(id="mini_hadouken")
        speaker.sync(match)
        self.assertIn("voice.hadouken", _cues(self.engine))


class SceneAudioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _engine()
        self.assets = AssetCatalogue(self.engine)
        self.assets.load()
        self.app = App(self.engine, self.assets, AppConfig(mode="cpu"))

    def test_title_and_select_play_their_state_music(self) -> None:
        self.app.set_scene(TitleScene(self.app))
        self.app._apply_pending()
        self.assertEqual(self.engine.music, "music.title")
        self.app.set_scene(CharacterSelectScene(self.app))
        self.app._apply_pending()
        self.assertEqual(self.engine.music, "music.select")

    def test_select_announces_the_highlighted_country(self) -> None:
        scene = CharacterSelectScene(self.app)
        scene.enter()  # Ryu is first: Japan
        self.assertEqual(_cues(self.engine)[-1], "country.japan")
        scene.handle_event(InputEvent("key_down", "d"))  # Ken: USA
        self.assertEqual(_cues(self.engine)[-1], "country.usa")

    def test_fight_and_results_music_follow_the_match(self) -> None:
        characters = load_characters()
        scene = FightScene(self.app, characters["ryu"], characters["ken"])
        scene.enter()
        self.assertEqual(self.engine.music, "music.round_start")
        self.assertIn("announcer.round", _cues(self.engine))

        for _ in range(COUNTDOWN_TICKS):
            scene.tick()
        self.assertEqual(self.engine.music, "music.ryu")
        self.assertIn("announcer.fight", _cues(self.engine))

        scene.match.winner = 0
        ResultsScene(self.app, scene.match, "local").enter()
        self.assertEqual(self.engine.music, "music.victory")

        scene.match.winner = 1
        ResultsScene(self.app, scene.match, "local", perspective=0).enter()
        self.assertEqual(self.engine.music, "music.game_over")

        scene.exit()
        self.assertIsNone(self.engine.music)


class SettingsSceneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _engine()
        self.assets = AssetCatalogue(self.engine)
        self.assets.load()
        self.app = App(self.engine, self.assets, AppConfig(mode="cpu"))

    def test_title_menu_opens_settings_and_escape_returns(self) -> None:
        title = TitleScene(self.app)
        title.activate(title.options.index("Settings"))
        self.app._apply_pending()
        self.assertIsInstance(self.app.scene, SettingsScene)
        scene = self.app.scene
        assert isinstance(scene, SettingsScene)
        scene.handle_event(InputEvent("key_down", "escape"))
        self.app._apply_pending()
        self.assertIsInstance(self.app.scene, TitleScene)

    def test_a_and_d_adjust_music_and_effects(self) -> None:
        scene = SettingsScene(self.app)
        scene.enter()
        audio = self.assets.audio
        music_start = audio.music_volume
        scene.handle_event(InputEvent("key_down", "d"))
        self.assertAlmostEqual(audio.music_volume, min(1.0, music_start + VOLUME_STEP))
        self.assertAlmostEqual(self.engine.music_volume, audio.music_volume)

        scene.handle_event(InputEvent("key_down", "s"))  # sound effects row
        effects_start = audio.sfx_volume
        scene.handle_event(InputEvent("key_down", "a"))
        self.assertAlmostEqual(audio.sfx_volume, max(0.0, effects_start - VOLUME_STEP))
        self.assertAlmostEqual(audio.music_volume, min(1.0, music_start + VOLUME_STEP))

    def test_settings_clamp_the_volumes(self) -> None:
        scene = SettingsScene(self.app)
        scene.enter()
        audio = self.assets.audio
        for _ in range(20):
            scene.handle_event(InputEvent("key_down", "a"))
        self.assertEqual(audio.music_volume, 0.0)
        for _ in range(20):
            scene.handle_event(InputEvent("key_down", "d"))
        self.assertEqual(audio.music_volume, 1.0)
        scene.handle_event(InputEvent("key_down", "s"))
        for _ in range(20):
            scene.handle_event(InputEvent("key_down", "d"))
        self.assertEqual(audio.sfx_volume, 1.0)

    def test_settings_render(self) -> None:
        scene = SettingsScene(self.app)
        scene.enter()
        scene.render()
        self.assertGreater(self.engine.frames, 0)


if __name__ == "__main__":
    unittest.main()
