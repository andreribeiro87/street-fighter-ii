"""Render representative screens to PNG without opening a visible window.

Uses the SDL dummy video driver, so it works over SSH and in CI.  Outputs go to
``build/preview`` and are only used for visual review.

Usage::

    python tools/render_preview.py build/preview
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.engine.pygame_engine import PygameEngine
from street_fighter_ii.game.app import (
    App,
    AppConfig,
    CharacterSelectScene,
    FightScene,
    TitleScene,
)
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.match import Match
from street_fighter_ii.game.render import MatchRenderer
from street_fighter_ii.game.rules import LOGICAL_HEIGHT, LOGICAL_WIDTH, TITLE


def main() -> None:
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "build/preview")
    output.mkdir(parents=True, exist_ok=True)
    engine = PygameEngine()
    engine.open(TITLE, LOGICAL_WIDTH, LOGICAL_HEIGHT, 1)
    assets = AssetCatalogue(engine)
    characters = assets.load()

    app = App(engine, assets, AppConfig())
    app.set_scene(TitleScene(app))
    app._apply_pending()
    assert app.scene is not None
    app.scene.render()
    engine.capture_frame(str(output / "title.png"))

    CharacterSelectScene(app).render()
    engine.capture_frame(str(output / "select.png"))

    select = CharacterSelectScene(app)
    select.render()
    engine.capture_frame(str(output / "select.png"))

    match = Match(characters["ryu"], characters["ken"])
    driver = (CpuController("medium", seed=3), CpuController("medium", seed=4))
    renderer = MatchRenderer(engine, assets)
    for _ in range(240):
        match.step(
            driver[0].choose_input(_obs(match, 0)),
            driver[1].choose_input(_obs(match, 1)),
        )
    renderer.render(match)
    engine.capture_frame(str(output / "fight.png"))

    for _ in range(120):
        match.step(
            driver[0].choose_input(_obs(match, 0)),
            driver[1].choose_input(_obs(match, 1)),
        )
    renderer.render(match)
    engine.capture_frame(str(output / "fight-later.png"))

    renderer.debug = True
    renderer.render(match)
    engine.capture_frame(str(output / "fight-debug.png"))

    scene = FightScene(app, characters["ryu"], characters["ken"])
    scene.render()
    engine.capture_frame(str(output / "fight-scene.png"))
    engine.close()
    print("wrote", ", ".join(sorted(p.name for p in output.glob("*.png"))))


def _obs(match: Match, index: int):
    from street_fighter_ii.game.app import observe

    return observe(match, index)


if __name__ == "__main__":
    main()
