"""Tuning constants.

Values are a playable recreation, not ROM-exact frame data: the assignment
supplies artwork, not the original game's memory.  Everything the simulation
needs lives here so balance changes never touch logic.
"""

from __future__ import annotations

# -- presentation ------------------------------------------------------------
LOGICAL_WIDTH = 384
LOGICAL_HEIGHT = 224
WINDOW_SCALE = 3
TITLE = "Street Fighter II — Ryu vs Ken"

# -- stage -------------------------------------------------------------------
STAGE_LEFT = 18  # fighter centre may not go left of this (pixels)
STAGE_RIGHT = 366  # ... or right of this
GROUND_Y = 196  # feet line in logical pixels

# -- simulation --------------------------------------------------------------
TICKS_PER_SECOND = 60
ROUND_SECONDS = 99
ROUNDS_TO_WIN = 2
MAX_HEALTH = 160
COUNTDOWN_TICKS = 150  # ~2.5 seconds of "FIGHT!" intro
ROUND_END_TICKS = 150
MATCH_END_TICKS = 240

# -- movement ----------------------------------------------------------------
WALK_FORWARD_SPEED = 2.0  # pixels per tick
WALK_BACKWARD_SPEED = 1.5
GRAVITY = 0.55
JUMP_VELOCITY = 11.0
JUMP_FORWARD_SPEED = 3.0
JUMP_BACKWARD_SPEED = 2.5
AIR_CONTROL = 0.0  # classic SFII: no air control after takeoff
PUSHBOX_WIDTH = 22
PUSHBOX_HEIGHT = 96
CROUCH_HEIGHT = 64

# -- combat ------------------------------------------------------------------
BLOCK_CHIP_DAMAGE = 2
DIZZY_THRESHOLD = 120
DIZZY_MAX_TICKS = 90
HITSTOP_TICKS = 6
THROW_RANGE = 40
THROW_DAMAGE = 22
KNOCKDOWN_TICKS = 46
GETUP_TICKS = 28
KO_FALL_TICKS = 60
REGEN_HEALTH_ON_ROUND = True

# -- network ----------------------------------------------------------------
DEFAULT_MULTICAST_GROUP = "239.255.42.99"
DEFAULT_MULTICAST_PORT = 42042
DISCOVERY_INTERVAL = 0.5
PEER_TIMEOUT = 5.0
INPUT_DELAY_TICKS = 3
#: How far ahead of the current tick a remote input may be labelled.
#: Anything beyond this is rejected instead of sitting in the queue forever.
INPUT_LOOKAHEAD_TICKS = 60
SNAPSHOT_INTERVAL_TICKS = 2
MAX_PACKET_BYTES = 1200
#: 3: projectile snapshots carry their move id (two fireball kinds).
PROTOCOL_VERSION = 3
