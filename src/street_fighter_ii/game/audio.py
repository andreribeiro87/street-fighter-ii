"""Sound cues and playback for the game states.

``assets/sounds/`` is organised by role, and this module is the single place
that maps those files to game cues:

* ``background/``  music for a game state: the title, the select screen, the
  round intro, the round result, game over, the victory fanfare and the two
  fighter themes;
* ``announcer/``   event calls (round, final round, fight, win, lose, perfect)
  plus the numbered round clips and the ``countries/`` clips used by the
  select screen;
* ``characters/``  fighter voices: the generic ``male`` clips for throws and a
  K.O., and the ``shoto`` calls Ryu and Ken share.

The source rip leaves ``announcer/1.wav``–``9.wav`` unnamed; they are the spoken
round numbers, played after the "round" call ("round", "one"; "round", "two").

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
    "announcer.you": "announcer/you.wav",
    "announcer.win": "announcer/win.wav",
    "announcer.lose": "announcer/lose.wav",
    "announcer.perfect": "announcer/perfect.wav",
    "announcer.1": "announcer/1.wav",
    "announcer.2": "announcer/2.wav",
    "announcer.3": "announcer/3.wav",
    "announcer.4": "announcer/4.wav",
    "announcer.5": "announcer/5.wav",
    "announcer.6": "announcer/6.wav",
    "announcer.7": "announcer/7.wav",
    "announcer.8": "announcer/8.wav",
    "announcer.9": "announcer/9.wav",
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
    "mini_hadouken": "voice.hadouken",
    "shoryuken": "voice.shoryuken",
    "tatsumaki": "voice.tatsumaki",
    "throw_punch": "voice.throw.1",
    "throw_kick": "voice.throw.2",
}

MUSIC_VOLUME = 0.1
SFX_VOLUME = 0.1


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
        self.music_volume = MUSIC_VOLUME
        self.sfx_volume = SFX_VOLUME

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

    def play(self, cue: str, *, volume: float | None = None) -> None:
        if cue in self.sfx:
            self.engine.play_sound(
                cue, volume=self.sfx_volume if volume is None else volume
            )

    def play_pair(self, first: str, second: str) -> None:
        """Play a split announcer phrase in order ("you" then "win")."""
        cues = [cue for cue in (first, second) if cue in self.sfx]
        if len(cues) == 2:
            self.engine.play_sound_pair(cues[0], cues[1], volume=self.sfx_volume)
        elif cues:
            self.engine.play_sound(cues[0], volume=self.sfx_volume)

    def music(self, cue: str, *, loop: bool = True) -> None:
        """Set the state music; asking for the track already playing is a no-op."""
        if cue == self.current_music:
            return
        path = self.music_files.get(cue)
        if path is None:
            self.stop_music()
            return
        self.engine.play_music(cue, str(path), loop=loop, volume=self.music_volume)
        self.current_music = cue

    def stop_music(self) -> None:
        if self.current_music is None:
            return
        self.engine.stop_music()
        self.current_music = None

    def set_music_volume(self, volume: float) -> None:
        self.music_volume = max(0.0, min(1.0, volume))
        if self.current_music is not None:
            self.engine.set_music_volume(self.music_volume)

    def set_sfx_volume(self, volume: float) -> None:
        self.sfx_volume = max(0.0, min(1.0, volume))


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
            # "Final round" is the last possible round (round 3 of a best of
            # three), not merely a round someone could win the match in.
            deciding_round = max(1, 2 * match.rounds_to_win - 1)
            if match.round_number >= deciding_round:
                self.audio.play("announcer.final")
            elif match.round_number <= 9:
                self.audio.play_pair(
                    "announcer.round", f"announcer.{match.round_number}"
                )
            else:
                self.audio.play("announcer.round")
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
                    self.audio.play_pair("announcer.you", "announcer.win")
                else:
                    self.audio.play_pair("announcer.you", "announcer.lose")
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
