"""Street Fighter II recreation — entry point.

The package is a thin CLI around :class:`street_fighter_ii.game.app.App`.
``--headless`` runs a CPU-vs-CPU match without a window, which is how the
simulation is smoke-tested in CI.
"""

from __future__ import annotations

import argparse
import sys

from street_fighter_ii.core.services import Services
from street_fighter_ii.game.app import App, AppConfig
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.rules import (
    DEFAULT_MULTICAST_GROUP,
    DEFAULT_MULTICAST_PORT,
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
    TITLE,
    WINDOW_SCALE,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="street-fighter-ii", description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("cpu", "local", "network", "model", "pixels"),
        default="cpu",
        help="starting game mode (menus can change it)",
    )
    parser.add_argument(
        "--difficulty",
        choices=("facil", "normal", "dificil"),
        default="normal",
        help="CPU reaction speed and aggression",
    )
    parser.add_argument("--scale", type=int, default=WINDOW_SCALE, help="window scale")
    parser.add_argument(
        "--engine",
        choices=("pygame", "bevy"),
        default="pygame",
        help="window/render backend (bevy needs the optional 'bevy' extra: "
        "pybevy==0.3.0rc1)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="start with collision boxes"
    )
    parser.add_argument(
        "--group", default=DEFAULT_MULTICAST_GROUP, help="multicast group"
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_MULTICAST_PORT, help="multicast port"
    )
    parser.add_argument(
        "--interface", default="", help="local interface address for multicast"
    )
    parser.add_argument("--name", default="", help="player name shown in LAN lobbies")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without a window (simulation smoke test)",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=0,
        help="with --headless: stop after this many simulation ticks",
    )
    parser.add_argument("--assets", default="", help="override the asset directory")
    parser.add_argument(
        "--checkpoint",
        default="models/policy.pt",
        help="with --mode model: path to the trained policy checkpoint",
    )
    parser.add_argument(
        "--pixel-checkpoint",
        default="models/pixel-policy.pt",
        help="with --mode pixels: path to the trained pixel policy checkpoint",
    )
    return parser


def run_headless(args: argparse.Namespace) -> int:
    from street_fighter_ii.controllers.cpu import CpuController
    from street_fighter_ii.engine.headless import HeadlessEngine
    from street_fighter_ii.game.app import LocalDriver
    from street_fighter_ii.game.assets import AssetCatalogue
    from street_fighter_ii.game.match import Match, Phase

    engine = HeadlessEngine()
    engine.open(TITLE, LOGICAL_WIDTH, LOGICAL_HEIGHT, args.scale)
    assets = AssetCatalogue(engine)
    characters = assets.load()
    match = Match(characters["ryu"], characters["ken"])
    driver = LocalDriver(
        CpuController(args.difficulty, seed=1), CpuController(args.difficulty, seed=2)
    )
    limit = args.ticks or 60 * 60
    for _ in range(limit):
        driver.advance(match)
        if match.phase is Phase.MATCH_OVER:
            break
    print(
        f"ticks={match.tick} phase={match.phase.value} rounds={match.wins} "
        f"health=({match.fighters[0].health.current},{match.fighters[1].health.current}) "
        f"window={'yes' if match.phase is Phase.MATCH_OVER else 'no'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.headless:
        return run_headless(args)

    if args.engine == "bevy":
        try:
            from street_fighter_ii.engine.bevy_engine import BevyEngine
        except ImportError as exc:  # pybevy is an optional extra
            raise SystemExit(
                "The Bevy engine needs pybevy 0.3.0rc1. Install it with "
                "`uv pip install 'pybevy==0.3.0rc1'` or via the 'bevy' extra "
                "(`pip install 'street-fighter-ii[bevy]'`)."
            ) from exc
        engine = BevyEngine()
    else:
        from street_fighter_ii.engine.pygame_engine import PygameEngine

        engine = PygameEngine()
    engine.open(TITLE, LOGICAL_WIDTH, LOGICAL_HEIGHT, args.scale)
    services = Services.instance()
    services.provide_engine(engine)
    assets = AssetCatalogue(engine)
    services.provide_assets(assets)
    assets.load()
    config = AppConfig(
        mode=args.mode,
        difficulty=args.difficulty,
        scale=args.scale,
        debug=args.debug,
        group=args.group,
        port=args.port,
        interface=args.interface,
        player_name=args.name,
        checkpoint=args.checkpoint,
        pixel_checkpoint=args.pixel_checkpoint,
    )
    app = App(engine, assets, config)
    try:
        app.run()
    finally:
        engine.close()
        Services.reset()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
