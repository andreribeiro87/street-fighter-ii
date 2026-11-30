"""Sound cues and playback for the game states.

``assets/sounds/`` is organised by role, and this module is the single place
that maps those files to game cues:

* ``background/``  music for a game state: the title, the select screen, the
  round intro, the round result, game over, the victory fanfare and the two
  fighter themes;
* ``announcer/``   event calls (round, final round, fight, win, lose, perfect)
  and the ``countries/`` clips used by the select screen;
* ``characters/``  fighter voices: the generic ``male`` clips for throws and a
  K.O., and the ``shoto`` calls Ryu and Ken share.

The nine ``announcer/N.wav`` clips are unnamed in the source rip, so they are
deliberately left unused instead of guessed at.

Playback goes through the engine's audio surface only, so the headless engine
records every cue for tests and a machine without an audio device simply plays
nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from street_fighter_ii.engine.base import Engine
from street_fighter_ii.game.data import ASSET_ROOT
from street_fighter_ii.game.match import Phase

if TYPE_CHECKING:  # pragma: no cover - typing only
    from street_fighter_ii.game.fighter import Fighter
    from street_fighter_ii.game.match import Match

#: Cue -> file, relative to the sound root.  Background tracks are streamed.
MUSIC_FILES: dict[str, str] = {
    "music.title": "background/02-the-world-warrior.mp3",
    "music.select": "background/03-player-select.mp3",
    "music.round_start": "background/04-start-battle.mp3",
    "music.round_end": "background/13-end-battle.mp3",
    "music.game_over": "background/15-game-over.mp3",
    "music.victory": "background/16-ranking.mp3",
    "music.ryu": "background/05-ryu.mp3",
    "music.ken": "background/09-ken.mp3",
}

#: Cue -> file for short one-shot effects, preloaded by the engine.
SFX_FILES: dict[str, str] = {
    "announcer.round": "announcer/round.wav",
    "announcer.final": "announcer/final.wav",
    "announcer.fight": "announcer/fight.wav",
    "announcer.win": "announcer/win.wav",
    "announcer.lose": "announcer/lose.wav",
    "announcer.perfect": "announcer/perfect.wav",
    "country.japan": "announcer/countries/japan.wav",
    "country.usa": "announcer/countries/usa.wav",
    "voice.ko": "characters/male ko.wav",
    "voice.throw.1": "characters/male throw 1.wav",
    "voice.throw.2": "characters/male throw 2.wav",
    "voice.hadouken": "characters/shoto hadouken .wav",
    "voice.shoryuken": "characters/shoto shoryuken.wav",
    "voice.tatsumaki": "characters/shoto tatsumaki senpukyaku.wav",
}

CHARACTER_MUSIC: dict[str, str] = {
    "ryu": "music.ryu",
    "ken": "music.ken",
}

CHARACTER_COUNTRY: dict[str, str] = {
    "ryu": "country.japan",
    "ken": "country.usa",
}

MOVE_VOICES: dict[str, str] = {
    "hadouken": "voice.hadouken",
    "shoryuken": "voice.shoryuken",
    "tatsumaki": "voice.tatsumaki",
    "throw_punch": "voice.throw.1",
    "throw_kick": "voice.throw.2",
}

MUSIC_VOLUME = 0.5
SFX_VOLUME = 0.9


class AudioDirector:
    """Loads the supplied sounds and plays cues.

    Loading is tolerant: a missing file, or an engine without an audio device,
    drops that cue instead of failing, so the game still runs from a partial
    asset tree and headless runs never touch a mixer.
    """

    def __init__(self, engine: Engine, root: Path | None = None) -> None:
        self.engine = engine
        self.root = root or ASSET_ROOT / "sounds"
        self.sfx: dict[str, Path] = {}
        self.music_files: dict[str, Path] = {}
        self.current_music: str | None = None

    def load(self) -> None:
        for cue, relative in SFX_FILES.items():
            path = self.root / relative
            if not path.is_file():
                continue
            self.engine.load_sound(cue, str(path))
            self.sfx[cue] = path
        for cue, relative in MUSIC_FILES.items():
            path = self.root / relative
            if path.is_file():
                self.music_files[cue] = path

    def play(self, cue: str, *, volume: float = SFX_VOLUME) -> None:
        if cue in self.sfx:
            self.engine.play_sound(cue, volume=volume)

    def music(self, cue: str, *, loop: bool = True) -> None:
        """Set the state music; asking for the track already playing is a no-op."""
        if cue == self.current_music:
            return
        path = self.music_files.get(cue)
        if path is None:
            self.stop_music()
            return
        self.engine.play_music(cue, str(path), loop=loop, volume=MUSIC_VOLUME)
        self.current_music = cue

    def stop_music(self) -> None:
        if self.current_music is None:
            return
        self.engine.stop_music()
        self.current_music = None


class MatchAudio:
    """Plays a match's cues by sampling its state once per tick.

    Sampling instead of subscribing to the event bus is deliberate: the network
    client only restores snapshots and never runs the simulation, so bus-only
    audio would leave it silent.  Phase, move and state changes are
    edge-triggered, so a cue fires once per transition.

    ``perspective`` is the local player's fighter index; it decides whether a
    round win is announced as "You win" or "You lose".
    """

    def __init__(self, audio: AudioDirector, *, perspective: int = 0) -> None:
        self.audio = audio
        self.perspective = perspective
        self._phase: Phase | None = None
        self._moves: list[str] = ["", ""]
        self._states: list[str] = ["", ""]

    def sync(self, match: Match) -> None:
        if match.phase is not self._phase:
            self._phase = match.phase
            self._enter_phase(match)
        for index, fighter in enumerate(match.fighters):
            self._fighter(index, fighter)

    def stop(self) -> None:
        self.audio.stop_music()

    # -- phase music and announcer calls -------------------------------------
    def _enter_phase(self, match: Match) -> None:
        phase = match.phase
        if phase is Phase.COUNTDOWN:
            final_round = max(match.wins) >= match.rounds_to_win - 1
            self.audio.play("announcer.final" if final_round else "announcer.round")
            if match.round_number == 1:
                self.audio.music("music.round_start", loop=False)
        elif phase is Phase.FIGHTING:
            self.audio.play("announcer.fight")
            self.audio.music(CHARACTER_MUSIC.get(match.fighters[0].character.key, ""))
        elif phase is Phase.ROUND_OVER:
            winner = match.round_winner
            if winner >= 0:
                if match.fighters[winner].health_ratio >= 1.0:
                    self.audio.play("announcer.perfect")
                elif winner == self.perspective:
                    self.audio.play("announcer.win")
                else:
                    self.audio.play("announcer.lose")
            self.audio.music("music.round_end", loop=False)

    # -- fighter voices ------------------------------------------------------
    def _fighter(self, index: int, fighter: Fighter) -> None:
        move = fighter.move
        move_id = move.id if move is not None else ""
        if move_id and move_id != self._moves[index]:
            self.audio.play(MOVE_VOICES.get(move_id, ""))
        self._moves[index] = move_id
        state = fighter.fsm.current_name
        if state == "ko" and self._states[index] != "ko":
            self.audio.play("voice.ko")
        self._states[index] = state
