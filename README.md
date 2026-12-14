# Street Fighter II — Ryu vs Ken

A playable recreation of Street Fighter II's Ryu-vs-Ken duel (Ken's harbour
stage), built for a software-engineering assignment. The goal is not ROM
accuracy: it is a small, pattern-driven, engine-independent simulation with a
scripted CPU, two locally-learned AI opponents, and two-player play over real
UDP multicast.

| Title | Fight |
| --- | --- |
| ![Title](docs/images/title.png) | ![Fight](docs/images/fight.png) |

The 384×224 canvas is letterboxed at an integer scale; HUD text uses the
arcade's own 8×8 bitmap font. Press `F1` in game to overlay the collision
boxes (`docs/images/fight-debug.png`).

## Quick start

```bash
uv sync                                     # pygame-ce + msgspec, Python ≥ 3.14
uv run street-fighter-ii                    # play (pygame backend)
uv run street-fighter-ii --headless --ticks 900   # CPU vs CPU, no window
uv run street-fighter-ii --engine bevy      # Bevy backend (uv sync --extra bevy)
uv sync --extra ai                          # learned AI opponents (torch; optional)
```

| Flag | Meaning |
| --- | --- |
| `--mode cpu\|local\|network\|model\|pixels` | opponent: scripted CPU, same-keyboard 2P, LAN, state-vector AI, pixel AI |
| `--difficulty easy\|medium\|hard` | scripted CPU reaction/aggression only (never damage) |
| `--engine pygame\|bevy` | rendering backend (`bevy` needs the `bevy` extra) |
| `--scale N`, `--debug`, `--assets DIR` | window scale, start with collision boxes, asset override |
| `--group / --port / --interface / --name` | multicast LAN settings |
| `--headless [--ticks N]` | run without a window |
| `--checkpoint`, `--pixel-checkpoint` | AI policy weights (`models/policy.pt`, `models/pixel-policy.pt`) |

### Controls & moves

| | Player 1 | Player 2 (local) |
| --- | --- | --- |
| Move / jump / crouch | `W A S D` | arrow keys |
| Punch L/M/H · Kick L/M/H | `Z X C` · `V B N` | `J K L` · `U I O` |
| Mini fireball | `F` | `H` |
| System | `Esc` menu · `P` pause · `F1` hitboxes | |

| Move | Input | Notes |
| --- | --- | --- |
| Hadouken | `↓ ↘ →` + punch | Ryu: stronger/slower · Ken: weaker/faster |
| Mini fireball | `F` / `H` | 4×4 px at 48 px/tick — the fast-mover stress case (see Collision) |
| Shoryuken | `→ ↓ ↘` + punch | knockdown; Ken's leaps further |
| Tatsumaki | `↓ ↙ ←` + kick | hurricane kick |
| Throw | close + `←/→` + M/H punch or kick | unblockable |

Blocking is holding **back** (add ↓ for low attacks). Specials chip through
guard. Best of three rounds, 99-second timer.

## How it works

The code is split into layers that only depend downwards. Gameplay never
imports a window library: only `PygameEngine` imports `pygame` and
`BevyEngine` imports `pybevy`; everything else exchanges plain data (asset-id
strings, integer rects, input masks, domain events). A headless engine
implements the same interface, so the whole game is testable with no display
or audio device.

```mermaid
flowchart TB
    GAME["game/ — scenes, match, fighter, render, audio"]
    AI["ai/ — learned policies (optional, isolated)"]
    NET["network/ — host/client sessions, discovery, protocol"]
    CTRL["controllers/ — keyboard, scripted CPU → InputFrame"]
    CORE["core/ — fixed-point, input, commands, FSM, observer"]
    ENG["engine/ — pygame · bevy · headless backends, game loop"]
    COL["collision/ — hull, broad phase, GJK, SAT, swept SAT (CCD)"]
    GAME --> CTRL --> CORE --> ENG
    GAME --> COL
    NET --> GAME
    AI --> GAME
```

### One tick (fixed 60 Hz, rendering never advances combat)

```mermaid
flowchart LR
    IN["InputFrame mask<br/>keyboard / CPU / AI / network"] --> BT["begin_tick<br/>sanitise mask, remember pose"]
    BT --> INT["interpret<br/>edges + motions → Command objects"]
    INT --> UPD["Fighter.update<br/>run 1 command, advance FSM,<br/>integrate motion + animation"]
    UPD --> COL["resolve collisions<br/>broad phase → role filter → SAT/CCD<br/>push apart, then apply hits"]
    COL --> PRJ["projectiles + round/timer checks"]
    PRJ --> EVT["publish MatchEvents<br/>HUD, audio, debug observe"]
    EVT --> RND["render once to back buffer"]
```

Key choices: elapsed time accumulates and whole 1/60 s ticks run, at most
five catch-up ticks per frame (a stall slows the game briefly instead of
replaying combat). Positions are fixed-point integers (1/256 px), converted
to pixels only when drawing, so replays and network snapshots are exact.

### Fighter state machine

Every fighter is always in exactly one state; transitions go through an
explicit table and illegal changes raise instead of corrupting pose/timers.

```mermaid
stateDiagram-v2
    [*] --> grounded
    grounded --> attack: button / special motion
    grounded --> air: jump
    grounded --> hitstun: hit / block
    grounded --> dizzy: dizzy threshold (after stun)
    grounded --> ko: health reaches 0
    grounded --> victory: round won
    air --> attack: air normal
    air --> grounded: landing
    air --> hitstun: anti-air hit
    attack --> grounded: recovery ends
    attack --> air: air move ends
    attack --> hitstun: attacker got hit
    hitstun --> grounded: stun ends
    hitstun --> knockdown: knockdown attack
    hitstun --> dizzy: dizzy threshold
    hitstun --> ko: health reaches 0
    knockdown --> getup: timer
    getup --> grounded: timer
    dizzy --> grounded: timer
    ko --> [*]
    victory --> [*]
```

Inputs from every source (keyboard, CPU, AI, network) travel the same path:
each controller emits one `InputFrame` bitmask per tick; the fighter
sanitises it (drops impossible pairs like left+right), derives button edges
from consecutive frames, and interprets them — plus motion history — into
command objects executed at most one per tick from a small bounded buffer.

### Collision

Regions are hand-authored convex shapes that follow the pose, tagged by
role: **push** (bodies keep apart), **hurt** (receives hits), **attack**
(active only during a move's active frames), **projectile**. A pair-rule
table decides which role combinations matter, so bodies never damage each
other and a fireball never hits its owner.

```mermaid
flowchart LR
    H["authored points<br/>→ convex hull (load time)"] --> B["broad phase<br/>sweep-and-prune over swept AABBs"]
    B --> F["role-pair filter"]
    F --> S["SAT overlap test<br/>normal + penetration"]
    F --> C["swept SAT (CCD)<br/>earliest time of impact"]
    S --> R["resolve: push separation<br/>or damage / block / throw"]
    C --> R
```

SAT is the authoritative overlap test; GJK distance is used for range checks
and debug output. CCD matters for fast movers: the mini fireball covers
48 px/tick, so it can sit on opposite sides of a hurtbox at consecutive
ticks with no end-of-tick overlap — the sweep over the tick's translation is
the only thing that reports the hit.

### LAN multiplayer (host-authoritative)

The host runs the only simulation; the client sends inputs and renders
snapshots — it never invents damage. Inputs are labelled with the tick they
apply to (3-tick delay, resent 3× so one lost datagram is covered), and
snapshots (typed `MatchSnapshot` structs, msgspec MessagePack, ≤1200 bytes)
are applied once per new tick, with animation-only advance in between.

```mermaid
sequenceDiagram
    autonumber
    participant H as Host (authority)
    participant G as Multicast group
    participant C as Client
    Note over H,G: Discovery — peers announce name + rules fingerprint every 0.5 s
    H->>G: Discovery(name, session, fingerprint)
    C->>G: Join / Ready
    H->>G: JoinAck → Start(start_tick, input_delay=3)
    loop Every tick
        C->>G: InputBatch(future ticks, mask)
        H->>H: Match.step → snapshot
        H->>G: Snapshot(tick, MatchSnapshot)
        C->>C: restore if new tick, else advance animations
    end
    Note over H,C: Silence > 5 s ends the session cleanly on both sides
```

Every packet carries version + session id and is dropped whole if stale,
duplicated, out of window, malformed, or from another build/session. A
missing input holds movement/guard but strips attack bits, so a lost
datagram never replays a punch.

```bash
uv run street-fighter-ii --interface 192.168.1.10   # run on both machines
# then pick "Multiplayer on local network" in both and Enter on the other player
```

## Code organisation

```
src/street_fighter_ii/
  core/         fixed-point, InputFrame, commands, FSM, observer/EventBus, Services
  engine/       Engine interface + pygame / bevy / headless backends + fixed-step loop
  collision/    hull, broad phase, GJK, SAT, swept SAT (CCD), collision world
  controllers/  keyboard + scripted CPU (both emit InputFrames)
  game/         app/scenes, assets, audio, moves, fighter FSM, match rules, rendering
  network/      typed wire protocol, multicast transport, discovery, host/client sessions, lobby
  ai/           learned policies (state + pixel), PPO training, abandoned world model
tools/          author-time asset pipeline, training, benchmarks, smoke tests (never imported at runtime)
tests/          unittest suite — headless, no display needed
docs/ARCHITECTURE.md   deeper engine/audio/pattern notes
```

### Why it's built this way

| # | Decision | Consequence |
| --- | --- | --- |
| D1 | Ports-and-adapters engine boundary (plain data only) | rules run headless; swapping pygame→bevy touches one file |
| D2 | Fixed 60 Hz timestep, bounded catch-up | fight speed never depends on frame rate; stalls don't replay combat |
| D3 | Fixed-point positions (1/256 px) | same inputs give identical results on every machine |
| D4 | Fighter FSM with enforced transition table | exactly one behaviour at a time; illegal changes fail loudly |
| D5 | One `InputFrame` + edge derivation + command buffer for all sources | keyboard/CPU/AI/network are interchangeable and replay-safe |
| D6 | Role-tagged convex hulls + broad phase + SAT | hits follow the pose; different roles behave differently |
| D7 | Swept SAT (CCD) over each tick's translation | fast limbs/fireballs can't tunnel through bodies |
| D8 | Frozen typed snapshots, restored once per tick | a client/replay shows the match without re-simulating or inventing hits |
| D9 | Host-authoritative + 3-tick input delay | damage is decided once, on one machine |
| D10 | Versioned, session-gated, typed (msgspec) packets, size-capped | foreign/malformed datagrams never touch the match |

Patterns in use: Command, State (fighter + scenes + match phases), Observer
(`EventBus` publishes events after resolution — views cannot influence
combat), Flyweight (shared immutable animations/moves), Prototype
(round/snapshot cloning), Component (`Motion`, `Health`, `AnimationPlayer`),
Double Buffer (384×224 back buffer presented once), Service Locator
(`Services`).

## AI opponents (optional)

Two PPO policies trained by self-play against scripted archetypes; the game
runs unchanged without torch (nothing in `game/`, `core/` or `network/`
imports `ai/`).

```bash
uv run street-fighter-ii --mode model     # state-vector policy
uv run street-fighter-ii --mode pixels    # plays from rendered frames only (4 × 96×56 CNN)
uv run python tools/train_policy.py --iterations 400 --episodes 24 --workers 12
uv run python tools/benchmark_policy.py --rounds 20   # add --pixel for the pixel policy
```

Both beat every scripted baseline strategy in measured benchmarks (state
policy 240/240 rounds; pixel ≈94% — numbers in `models/benchmark*.json`,
curves via `tools/plot_training.py`). Training is multi-process because the
pure-Python sim can't be vectorised; each worker pins `torch.set_num_threads(1)`.
An earlier JEPA world-model planner (`ai/world_model.py`, `ai/planner.py`)
was abandoned: damage is a ~1% event, so an MSE prediction objective learns
"no damage" and can't plan wins — PPO optimises winning directly.

## Sound & assets

`game/audio.py` maps game state to cues: streamed looping music per scene
(title → select → round intro → fighter theme → result), preloaded announcer
and fighter-voice clips fired on transitions. Title-screen **Settings** sets
music/SFX volume in 10% steps (session-only). No audio device → silent no-op.

Sprites/music are the assignment's supplied rips; derived assets are produced
by `tools/` and committed (`assets/generated/`, `assets/frames/`,
`assets/animations.json`): `inspect_sheet.py` → `prepare_sprites.py`
(transparent sprites) → `compose_stage.py` (Ken's stage) →
`preview_animations.py`. Artwork is Capcom's, for educational use; the MIT
licence covers this code only.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .   # headless suite
.venv/bin/ruff check src tests tools
.venv/bin/python tools/network_smoke.py --interface <lan-address>   # real multicast loopback
```

Coverage: collision geometry (incl. the tiny-projectile CCD case), fixed-point
determinism, FSM guards, guard/damage/specials/KO flow, snapshot round-trips,
protocol/discovery/session rules, audio cue state machine, letterbox/font
metrics, both AI policies. See `docs/ARCHITECTURE.md` for the test map.

## Limitations

* Ryu and Ken only; frame data/hitboxes are authored recreation values, not ROM data.
* LAN play is trusted-network only (no auth/encryption, one client per host,
  no rollback — expect slight stepping on a laggy link).
* Bevy backend plays no audio yet (mp3 music vs Bevy's wav/ogg decoding) and needs a GPU.
* AI policies are trained against scripted opponents and self-play, not humans;
  both sample actions rather than taking the argmax.
* `MatchSnapshot` omits some simulation bookkeeping, so it is not a perfect
  rewind — fine for the authoritative network path, not for exact replay.
