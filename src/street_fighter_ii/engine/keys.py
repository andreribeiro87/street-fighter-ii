"""Logical key names shared by every engine implementation."""

from __future__ import annotations

# Player one reads the left hand of the keyboard, player two the right hand.
KEY_LEFT = "left"
KEY_RIGHT = "right"
KEY_UP = "up"
KEY_DOWN = "down"

KEY_ENTER = "enter"
KEY_ESCAPE = "escape"
KEY_SPACE = "space"
KEY_BACKSPACE = "backspace"
KEY_TAB = "tab"
KEY_F1 = "f1"

P1_KEYS = {
    KEY_LEFT: "a",
    KEY_UP: "w",
    KEY_RIGHT: "d",
    KEY_DOWN: "s",
}

P2_KEYS = {
    KEY_LEFT: "left",
    KEY_UP: "up",
    KEY_RIGHT: "right",
    KEY_DOWN: "down",
}

#: Logical name -> character printed in help text.
DISPLAY_NAMES = {
    "a": "A",
    "s": "S",
    "d": "D",
    "w": "W",
    "z": "Z",
    "x": "X",
    "c": "C",
    "q": "Q",
    "e": "E",
    "f": "F",
    "g": "G",
    "h": "H",
    "r": "R",
    "t": "T",
    "v": "V",
    "b": "B",
    "j": "J",
    "k": "K",
    "l": "L",
    KEY_LEFT: "←",
    KEY_RIGHT: "→",
    KEY_UP: "↑",
    KEY_DOWN: "↓",
    KEY_ENTER: "Enter",
    KEY_ESCAPE: "Esc",
    KEY_SPACE: "Space",
    KEY_BACKSPACE: "Backspace",
    KEY_TAB: "Tab",
    KEY_F1: "F1",
}
