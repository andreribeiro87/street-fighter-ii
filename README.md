# Street Fighter II — Ryu vs Ken (PyGame recreation)

A playable recreation of Street Fighter II's core duel — Ryu against Ken on Ken's
harbour stage — built for a software-engineering assignment. The point of the
project is not ROM accuracy: it is a **pattern-driven, engine-independent
simulation** with an optional CPU opponent and two-player LAN play over real UDP
multicast.

| Title | Character select |
| --- | --- |
| ![Title](docs/images/title.png) | ![Select](docs/images/select.png) |

| Fight | Collision debug (`F1`) |
| --- | --- |
| ![Fight](docs/images/fight.png) | ![Debug](docs/images/fight-debug.png) |

The 384×224 canvas is letterboxed at an integer scale, so the aspect ratio is
never distorted and the window can be resized freely. HUD and menu text use the
arcade's own 8×8 bitmap font from the supplied rip, so it stays pixel-crisp:

![Window fit](docs/images/window-fit.png)

## Quick start

```bash
uv sync                                   # pygame-ce + msgspec, Python 3.15
uv run street-fighter-ii                  # console script
.venv/bin/python -m street_fighter_ii     # or a module entry point
.venv/bin/python -m street_fighter_ii --headless --ticks 900
```

### Command line

| Flag | Meaning |
| --- | --- |
| `--mode cpu\|local\|network` | starting mode (menus can change it) |
| `--difficulty facil\|normal\|dificil` | CPU reaction time and aggression |
| `--scale N` | window scale (logical canvas is 384×224) |
| `--debug` | start with collision boxes visible (F1 toggles in game) |
| `--group / --port / --interface` | multicast settings |
| `--name` | player name in LAN lobbies |
| `--headless [--ticks N]` | run CPU vs CPU without a window (smoke test) |

### Controls

| Action | Player 1 | Player 2 (local mode) |
| --- | --- | --- |
| Move / jump / crouch | `W A S D` | arrow keys |
| Light / medium / heavy punch | `Z X C` | `J K L` |
| Light / medium / heavy kick | `V B N` | `U I O` |
| Mini fireball | `F` | `H` |
| System | `Esc` menu · `P` pause · `F1` collision boxes · title-screen Settings for volume | |

### Moves

| Move | Input | Ryu | Ken |
| --- | --- | --- | --- |
| Hadouken (fireball) | `↓ ↘ →` + any punch | stronger, slower | weaker, faster |
| Mini fireball | `F` (P1) · `H` (P2) | 4×4 px, 48 px/tick | same |
| Shoryuken (dragon punch) | `→ ↓ ↘` + any punch | one-hit knockdown | stronger, longer leap |
| Tatsumaki (hurricane kick) | `↓ ↙ ←` + any kick | knocks down | more hits |
| Throw | close, `←/→` + medium/heavy punch or kick | ✓ | ✓ |

Blocking is holding **back**. Standing guard stops high/mid and jumping attacks;
crouching guard stops low attacks but loses to jump-ins. Specials chip a little
health through guard. Best of three rounds, 99-second timer.

The mini fireball has its own key rather than a motion (`↓ ↘ →` + kick still
throws the hadouken). It is deliberately tiny and fast: it can sit on either
side of a body at consecutive ticks, so a point-in-time overlap would miss it.
The hit is found by the swept SAT in `collision/ccd.py`, and
`tests/test_collision.py` pins that exact case.

## Sound

The supplied soundtrack is wired to game state, announcer events and fighter
reactions:

| State / event | Sound |
| --- | --- |
| Title, character select, LAN lobby | `02-the-world-warrior`, `03-player-select` |
| Round countdown | "Round" + the spoken round number, `04-start-battle` on round one; the deciding third round gets "Final round" |
| Fight | the selected fighter's theme (`05-ryu` / `09-ken`) and "Fight!" |
| Round result | "You win" / "You lose" / "Perfect!" (split clips queued back to back) and `13-end-battle` |
| Match result | `16-ranking` fanfare, or `15-game-over` when the local player lost |
| Select cursor | Japan/USA call for the highlighted fighter |
| Hadouken / mini fireball, Shoryuken, Tatsumaki, throw | the matching fighter voice |
| K.O. | the K.O. voice |

`background/` tracks are streamed and looped per state; `announcer/` and
`characters/` clips are preloaded effects. The **Settings** entry on the title
screen sets music and sound-effects volume in 10% steps; changes apply
immediately and last for the session. Only the Ryu/Ken themes and the
`shoto`/`male` voices apply to the two playable fighters. Without an audio
device the game still runs silently; the headless engine records cues instead
of playing them.

## Game modes

* **1 player (CPU)** — a small scripted CPU controller. Difficulty only changes
  reaction delay, decision cadence, guard and special frequency; it never alters
  damage or reads future input.
* **2 players (same keyboard)** — two controllers, one machine.
* **Multicast LAN** — host/client over a real multicast group, with automatic
  peer discovery (see below).

## How the code is organised

```
src/street_fighter_ii/
  core/        engine-independent primitives (input, FSM, commands, observer, services)
  engine/      abstraction + pygame implementation + headless engine + game loop
  collision/   hull, broad phase, GJK, SAT, swept SAT (CCD), collision world
  controllers/ keyboard and CPU controllers (both emit InputFrames)
  game/        assets, audio, moves, fighter states, match rules, rendering, scenes
  network/     protocol, multicast transport, discovery, host/client sessions, lobby
tools/         author-time asset pipeline and smoke tests (never imported at runtime)
tests/         unittest suite (headless, no Pygame needed for the core)
```

`PygameEngine` is the only production module that imports `pygame`. Everything
else exchanges plain data: asset ids, integer rects, `InputFrame` masks and
domain events. Adding another engine means implementing `Engine` — not touching
gameplay.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pattern map, FSM
diagrams, collision details and network protocol.

## Patterns and where they actually appear

| Pattern | Role |
| --- | --- |
| **Command** | Input is interpreted into `MoveCommand` / `JumpCommand` / `AttackCommand` objects with an `execute(fighter)` method and a small queued buffer. Keyboard, CPU and network all produce the same commands. |
| **Flyweight** | `Animation`, `Move`, hull/normal caches and state handlers are shared immutable data; fighters only hold timers and references. |
| **Observer** | `EventBus` publishes `MatchEvent`s (`hit`, `blocked`, `round_over`, …) after the tick is resolved; the HUD/debug views subscribe and cannot influence combat. |
| **Prototype** | `RoundPrototype` is cloned for every round reset; `MatchSnapshot` / `FighterSnapshot` are value copies used by replays and the network. |
| **Singleton** | `Services` owns the engine and asset catalogue for the running application, with explicit `reset()` for tests. Fighters and matches are never singletons. |
| **State** | `StateMachine` with an explicit transition table drives every fighter (`grounded`, `air`, `attack`, `hitstun`, `knockdown`, `getup`, `dizzy`, `ko`, `victory`), plus the app scenes and the match phases. |
| **Double Buffer** | The whole frame is drawn into the 384×224 software back buffer, then scaled and presented once. |
| **Game Loop** | Fixed 60 Hz accumulator with bounded catch-up; rendering never advances combat. |
| **Update** | Every actor/component has `update()` advancing exactly one tick. |
| **Subclass Sandbox** | Fighter behaviours are built on `Fighter` helpers (`play`, `start_jump`, `set_timer`, `emit`) and state classes override `enter/update/exit` only. |
| **Component** | `Motion`, `Health`, `AnimationPlayer` compose the fighter; no ECS framework. |
| **Event queue** | Native engine events are normalised and drained every frame; a bounded queue feeds the lobby/session at tick boundaries. |
| **Service Locator** | `Services.instance()` resolves the engine/assets for scenes; simulation code receives dependencies explicitly. |

## Collision pipeline

Combat uses **authored convex regions**, not sprite silhouettes: pushboxes keep
bodies apart, hurtboxes receive hits (two convex pieces per stance — a
decomposition, not one hull over the whole body), and attack boxes exist only
during a move's active frames.

1. **Convex hull** (`collision/hull.py`) — monotone chain at load time, CCW
   winding, cached normals; degenerate input is rejected.
2. **Broad phase** (`collision/broadphase.py`) — sweep-and-prune over *swept*
   AABBs, filtered by role (attack/hurt, push/push, projectile/hurt, …).
3. **GJK** (`collision/gjk.py`) — non-overlapping distance with witness points,
   bounded iterations; used for range admission and debug output.
4. **SAT** (`collision/sat.py`) — authoritative overlap, contact normal and
   penetration, including touching and containment.
5. **CCD** (`collision/ccd.py`) — swept SAT over each pair's translation, so a
   fast limb or fireball cannot tunnel through a hurtbox between ticks. The
   mini fireball is the stress case: 4×4 px at 48 px/tick leaves no end-of-tick
   overlap on some trajectories, and the sweep still reports the hit.

`tools/render_preview.py` and `F1` draw the live boxes. The suite cross-checks
GJK distance against an independent polygon-distance implementation and the broad
phase against brute force.

## LAN multiplayer (multicast)

Both peers join a UDP multicast group. **The host is authoritative**: it runs the
simulation; the client sends inputs and renders snapshots.

* **Discovery** — every instance announces `name`, session id, rules fingerprint
  and port a few times per second. The lobby lists compatible peers; incompatible
  builds are marked instead of being offered.
* **Handshake** — `Join` → `JoinAck` → `Ready` → `Start(start_tick, delay)`.
  The session id is the one the host already announced in discovery; both sides
  filter every packet by it, so it must never be regenerated.
* **Time sync** — four-timestamp `Ping`/`Pong` gives RTT and a clock offset; the
  start is scheduled against a future host tick.
* **Input delay** — three ticks by default. Host and client label inputs with the
  tick they apply to; the client estimates the host tick from snapshots and
  resends the same input for three consecutive ticks so a lost datagram is
  usually covered.
* **Snapshots** — the host broadcasts the full match state every two ticks; the
  client restores it each tick and never invents damage.
* **Loss/disconnect** — missing remote input holds movement/guard but never
  replays attack edges; silence for five seconds ends the session cleanly.
* **Tick validation** — inputs outside `[current, current + lookahead]` are
  dropped, snapshots must be strictly newer than the last accepted one, and
  out-of-order pongs are ignored, so a late or duplicated packet can never
  rewind state.
* **Bounds** — packets are capped at 1200 bytes, decoded as typed msgspec
  MessagePack (a snapshot is a nested Struct, not an opaque blob), and rejected
  on version/session mismatch. No pickle, no JSON.

Run two instances on the same machine (Keychain may ask once about the local
network):

```bash
uv run street-fighter-ii --interface 192.168.1.10
uv run street-fighter-ii --interface 192.168.1.10
```

Pick *Multiplayer on local network* in both, then Enter on the other player. On a
network that blocks multicast, the lobby stays empty; pass `--interface` with the
LAN address, and allow the app through the firewall.

## Asset pipeline

The supplied sheets are irregular rips (irregular cells, opaque per-cell
backgrounds in several shades, edition duplicates). Original files stay
untouched; derived data is produced by the tools and committed:

1. `tools/inspect_sheet.py` — profiles the sheet, splits animation bands and
   writes frame rectangles to `assets/frames/*.json`.
2. `tools/preview_animations.py` — renders the curated table for visual review.
3. `assets/animations.json` — hand-curated mapping from game animations to sheet
   bands, with per-frame tick durations (both fighters, 30 animations each).
4. `tools/prepare_sprites.py` — flood-fills only the *border-connected* per-cell
   background and writes `assets/generated/*-sprites.png` with transparency.
5. `tools/compose_stage.py` — composes Ken's stage backdrop and dock floor from
   the layer rip into `assets/generated/ken-stage.png`.

Re-run all of it with:

```bash
python tools/inspect_sheet.py assets/sprites/08-ryu.png build/sheets
python tools/prepare_sprites.py
python tools/compose_stage.py
python tools/preview_animations.py assets/animations.json build/preview
```

Artwork is Capcom's, supplied with the assignment for educational use; the
MIT licence applies to this code only.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -t .   # 186 tests
.venv/bin/ruff check src tests tools
.venv/bin/python -c "from street_fighter_ii import main; raise SystemExit(main(['--headless','--ticks','900']))"
.venv/bin/python tools/network_smoke.py --interface <lan-address>
.venv/bin/python tools/multicast_pair.py client --interface <lan-address> &
.venv/bin/python tools/multicast_pair.py host --interface <lan-address>
```

Last run on this machine:

* `186 tests` — OK (collision geometry, movement direction for both players,
  sprite orientation and hitbox alignment, guard, specials, KO/round flow,
  snapshots, determinism, CPU legality, protocol, discovery, session-id
  agreement, network input routing, snapshot animation fidelity (attacks and
  idle), wire format and version gating, tick-window validation, network
  pause/input routing, session scheduling, scene/network integration, debug
  overlay toggling, window letterboxing, round-winner state, bitmap-font
  metrics, the audio cue state machine, round-call ordering and the volume
  settings scene, the dedicated-key mini fireball, the tiny-projectile CCD
  sweep, the high-attack and medium-kick hitbox heights and the crouch pose).
* `ruff check` — all checks passed; `ruff format --check` — clean.
* Headless CPU match: `ticks=900 phase=fighting rounds=[0, 0] health=(66,76)`
  (CPU traders land hits).
* Real multicast loopback smoke: `handshake=ok`, snapshots received, packet
  counters moving.
* Real mixer smoke (SDL dummy video): title → select → round → fight switched
  `music.title` → `music.select` → `music.round_start` → `music.ryu`, with
  announcer channels playing; "you" then "win" were verified to play in order
  on one channel, the settings menu moved the live music volume 0.5 → 0.4, and
  a full CPU match ran intro → two round results → match over without a mixer
  error.
* Mini fireball smoke (SDL dummy video): `F` produced `mini_hadouken` with its
  voice, its 4×4 ball moved 48 px in one tick, and the rendered frame showed
  the streak and bright core; QCF+MK produced `hadouken` again.

A two-*machine* LAN session was not available here, so the transport was
exercised with real multicast sockets both in-process and across **two OS
processes** (`tools/multicast_pair.py`: `host: join received, ack sent`,
`client: join ack received`) plus an in-memory transport for deterministic tests.
Expect to verify firewall/multicast behaviour on the target network.

## Limitations

* Ryu and Ken only; no super moves, bonus stages, endings or arcade ladder.
  Only their themes and the `shoto`/`male` voices are used; the rest of the
  supplied soundtrack belongs to absent characters and modes.
* A draw round has no announcer call, and audio volumes are session-only: no
  settings file is written, so they reset on restart.
* Frame data and hitboxes are authored recreation values, not extracted ROM
  data; animation-to-band mapping is curated from the sheets and may not match
  every arcade frame.
* Trusted-LAN multiplayer: no authentication or encryption, one client per host,
  three-tick input delay, authoritative snapshots every two ticks rather than
  rollback; expect slight motion stepping on a laggy link.
