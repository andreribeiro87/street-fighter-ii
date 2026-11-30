"""Asset catalogue: the only place that turns metadata into engine resources.

Images are registered with the engine by logical id; rendering asks the
catalogue for a frame and hands plain ids/rects to the engine.  No surface ever
escapes the engine layer.
"""

from __future__ import annotations

from pathlib import Path

from street_fighter_ii.engine.base import Engine
from street_fighter_ii.game.audio import AudioDirector
from street_fighter_ii.game.data import (
    ASSET_ROOT,
    Character,
    SpriteFrame,
    load_characters,
)

STAGE_IMAGE = "stage.ken"


class AssetCatalogue:
    def __init__(self, engine: Engine, root: Path | None = None) -> None:
        self.engine = engine
        self.root = root or ASSET_ROOT
        self.characters: dict[str, Character] = {}
        self.stage_image = STAGE_IMAGE
        self.audio = AudioDirector(engine, self.root / "sounds")

    def load(self) -> dict[str, Character]:
        self.characters = load_characters(self.root)
        for key, character in self.characters.items():
            # The generated sheet is the same artwork with per-cell backgrounds
            # removed; see tools/prepare_sprites.py.
            sheet = self.root / "generated" / f"{key}-sprites.png"
            if not sheet.exists():
                sheet = (
                    self.root
                    / "sprites"
                    / f"{'08-ryu' if key == 'ryu' else '06-ken'}.png"
                )
            self.engine.load_image(character.sheet_image, str(sheet))
        stage = self.root / "generated" / "ken-stage.png"
        if stage.exists():
            self.engine.load_image(STAGE_IMAGE, str(stage))
        title = self.root / "sprites" / "40-title.png"
        if title.exists():
            self.engine.load_image("title", str(title))
        # The supplied rip contains the arcade's own 8x8 bitmap font; using it
        # keeps HUD/menu text pixel-identical to the artwork instead of scaling
        # a tiny TrueType face up into mush.
        font_sheet = self.root / "sprites" / "34-game-text-fonts.png"
        if font_sheet.exists():
            self.engine.load_bitmap_font(
                "font.arcade", str(font_sheet), origin=(1, 1), glyph=(8, 8)
            )
        self.audio.load()
        return self.characters

    def draw_sprite(
        self,
        frame: SpriteFrame,
        feet_x: int,
        feet_y: int,
        facing: int,
        *,
        alpha: int = 255,
    ) -> None:
        self.engine.draw_image(
            frame.image,
            frame.source,
            frame.destination(feet_x, feet_y, facing),
            flip_x=frame.mirrored(facing),
            alpha=alpha,
        )
