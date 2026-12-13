# Architecture

Ryu vs Ken is split into four layers that only depend downwards:

```
        ┌──────────────────────────────────────────────┐
        │  game/  scenes · match · fighter · render    │  gameplay + presentation
        ├──────────────────────────────────────────────┤
        │  controllers/  keyboard · cpu                │  produces InputFrames
        ├──────────────────────────────────────────────┤
        │  core/  fixed · input · command · FSM · ...  │  engine-independent rules
        ├──────────────────────────────────────────────┤
        │  engine/  ABC · pygame · bevy · headless     │  window, timing, drawing, audio,
        ├──────────────────────────────────────────────┤
        │                                              │  resources
        ├──────────────────────────────────────────────┤
        │  collision/  hull · SAT · GJK · CCD          │  geometry
        └──────────────────────────────────────────────┘
```

`network/` wraps the game (sessions call `Match.step` on the host), and `tools/`
is author-time only.

## Why it is engine-independent

`PygameEngine` is the only production module importing `pygame` (and
`BevyEngine` the only one importing `pybevy`). The boundary
(`engine/base.py`) exposes:

```python
open / close / poll_events / now / delay
load_image / load_bitmap_font / load_sound / begin_frame
draw_image / draw_rect / draw_ellipse / draw_text / measure_text / end_frame
play_sound / play_sound_pair / play_music / stop_music / set_music_volume
```

Text is drawn with the arcade's 8×8 bitmap font (`assets/sprites/34-game-text-fonts.png`,
a 16-column ASCII grid). `size` is the rendered glyph height, so sizes are
multiples of 8; the engine caches scaled glyphs and falls back to a TrueType face
when no bitmap font is registered.

Everything crossing it is plain data: asset-id strings, integer rectangles,
`(r,g,b)` tuples and `InputEvent(kind, key)`. No `Surface`, `Rect`, `Sound` or
SDL event leaves an engine. `HeadlessEngine` implements the same interface for
tests, CI and the CPU-only smoke run, so the entire game (minus pixels and
sound) is testable without a display.

Two backends ship, selected with `--engine pygame|bevy`:

* `PygameEngine` — immediate mode. Draws into a 384×224 software back buffer,
  scales it with `fit_rect` (integer scaling where possible) and presents once
  per frame. `GameLoop` drives it with a while-loop.
* `BevyEngine` — retained mode over Bevy 0.19 via `pybevy` 0.3.0rc1. The same
  immediate-mode calls are bridged to `Sprite` entities: each frame despawns the
  previous frame's entities and respawns from the recorded calls, so both
  backends render from identical gameplay code. An `AutoMin` orthographic
  camera maps the 384×224 top-left-origin canvas onto the window (pixel art uses
  nearest filtering), and `draw_rect(width>0)` becomes four filled bars.

Bevy/winit owns the platform event loop on the main thread, so an engine can
declare `hosts_loop = True` and implement `run_host(frame)`; `App.run` then hands
it a per-frame callback (`App._host_frame`: fixed-step advance + render) instead
of running `GameLoop.run`, which would compete with winit. Bevy's `Time` delta
replaces the engine clock, and quitting writes `AppExit`.

The Bevy backend deliberately inherits the no-op audio defaults: Bevy's decoder
handles wav/ogg while this project streams mp3 music, and an unsupported
container panics the playback thread. The wav cues can be wired through
`AudioPlayer`/`AudioSource` later without touching gameplay code.

The simulation contracts are also small:

```python
Match.step(first: InputFrame, second: InputFrame) -> list[MatchEvent]
Match.snapshot() -> MatchSnapshot            # msgspec Struct, network-safe
Match.restore(snapshot)                      # used by client + replay
Controller.choose_input(observation) -> InputFrame
```

## Fixed-step loop

`GameLoop` accumulates real time and runs whole `1/60 s` ticks, capped at five
catch-up ticks (a stalled machine slows down rather than skipping combat
windows). Rendering happens once per frame and never advances gameplay.

Per tick, `Match.step` runs:

1. `fighter.begin_tick(input)` — sanitise mask, append facing-independent
   direction sample, remember previous pose (for CCD).
2. `fighter.interpret()` — button edges → `Command` objects in a small buffer.
3. `fighter.update()` — one command executes, the FSM advances, animation and
   motion integrate, facing updates.
4. `_resolve_collisions()` — rebuild colliders, broad phase, role filtering,
   push separation, hit resolution (same-time contacts collected before
   applying damage).
5. `_update_projectiles()` and round checks.
6. Observer events are published after resolution.

## Audio

`game/audio.py` is the only module that knows which supplied file plays when:

| Role | Files | Used for |
| --- | --- | --- |
| state music | `background/` (streamed, looped) | title, select, round intro, fighter theme, round result, victory / game over |
| announcer | `announcer/` and `announcer/countries/` (preloaded) | round, final round, fight, win, lose, perfect, select-screen country |
| fighter voices | `characters/` (preloaded) | specials, throws and K.O. (`shoto` / `male` scopes) |

`AudioDirector` loads the tree through the engine, drops missing files and
switches state music only when the cue actually changes. `MatchAudio` is
sampled by `FightScene` once per tick: phase transitions fire the announcer
calls and state music, a new `fighter.move.id` fires that move's voice, and
entering `ko` fires the K.O. voice. Sampling instead of subscribing to the
event bus is deliberate — the network client restores snapshots and never runs
the simulation, so a bus-only listener would leave it silent. Edge-triggering
keeps every cue to once per transition.

Round calls are split across clips: `round.wav` then the spoken number
(`1.wav`…), and only the deciding third round (2 × rounds − 1) uses
`final.wav`. Round results queue `you.wav` + `win.wav`/`lose.wav` through
`play_sound_pair`, which uses one mixer channel so the second clip follows the
first instead of overlapping it; `perfect.wav` replaces the phrase on a
flawless round.

`SettingsScene` (title screen) exposes music and effect volumes in 10% steps:
`AudioDirector.set_music_volume` clamps the value and pushes it to the playing
track through `Engine.set_music_volume`, so the change is audible immediately;
effect volume applies to the next effect. Values are session-only.

`PygameEngine` owns the mixer (effects preloaded, music streamed); when the host
has no audio device the mixer stays uninitialised and every audio call is a
no-op. `HeadlessEngine` records loaded ids and played cues, so the state
machine is covered by ordinary headless tests.

## Patterns → code

| Pattern | File(s) | Notes |
| --- | --- | --- |
| Command | `core/command.py` | `MoveCommand`, `JumpCommand`, `AttackCommand`, `CommandBuffer` |
| Flyweight | `game/data.py`, `game/moves.py` | immutable `Animation`/`Move` shared by both fighters |
| Observer | `core/observer.py` | `EventBus` + `MatchEvent`; `Match.publish` after resolution |
| Prototype | `game/match.py` | `RoundPrototype.clone()`, snapshot/restore value copies |
| Singleton | `core/services.py` | one `Services` per app, `reset()` for tests |
| State | `core/state.py`, `game/states.py`, `game/app.py` | fighter FSM + scene FSM; explicit transition tables |
| Double Buffer | `engine/pygame_engine.py` | 384×224 back buffer scaled and presented once |
| Game Loop | `engine/loop.py` | fixed timestep + bounded catch-up |
| Update | actors/components | `Fighter.update`, `Motion.integrate`, `AnimationPlayer.tick` |
| Subclass Sandbox | `game/fighter.py`, `game/states.py` | states use `play/start_jump/set_timer/emit` |
| Component | `game/components.py` | `Motion`, `Health`, `AnimationPlayer` |
| Event queue | `engine/base.py`, `game/app.py` | normalised input events drained per frame |
| Service Locator | `core/services.py` | engine/assets resolution at scene level |

## Fighter FSM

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

`states.TRANSITIONS` is enforced by `StateMachine.transition`; an illegal change
raises instead of corrupting animation or timers.

Match phases: `countdown → fighting → round_over → (next round | match_over)`.

## Collision pipeline

* **Authored geometry** — local shapes are `(x, y)` point tuples with the origin
  at the feet, `+x` forward and `+y` up. The fighter mirrors them by facing and
  translates by pose, which keeps data small and readable.
* **Sprite orientation** — every supplied rip is drawn looking *left*, so
  `data.SOURCE_FACING = -1` is the single source of truth: a fighter facing left
  draws unflipped, facing right mirrors. `SpriteFrame.mirrored()` drives both the
  flip and the feet anchor, so the artwork and the hitboxes can never disagree.
* **Hull** — monotone chain (CCW, no collinear points, area check) runs at load;
  normals and AABBs are cached on the immutable `Polygon`.
* **Broad phase** — sweep-and-prune over swept AABBs (`aabb_swept`), then role
  filtering (`attack/hurt`, `projectile/hurt`, `projectile/projectile`,
  `push/push`). With two fighters and a few projectiles this beats a tree.
* **SAT** — minimum-overlap axis over both polygons' normals, normal oriented
  from A to B, contact point via support. Touching counts as contact with zero
  penetration; containment is handled because every axis is tested.
* **GJK** — bounded-iteration distance with a simplex closest-point routine,
  barycentric witness points and a convergence flag. Used for range admission
  and debug; a non-converged result is reported, never treated as a miss.
* **CCD** — swept SAT intersects the per-axis overlap intervals over the tick's
  relative translation and returns the earliest time of impact. A shape change
  between ticks is covered by testing the new pose immediately.
  The mini fireball (4×4 px at 48 px/tick) is the stress case: its
  end-of-tick pose can be clear of the body, so the swept pair is the only
  thing that reports the hit.

The test suite cross-checks GJK against an independent segment-edge distance and
the broad phase against brute-force pair enumeration.

## Input and specials

`InputFrame` is one integer mask (`Button` flags). Edges are derived from
consecutive frames by the fighter, so replays and the network cannot inject an
extra press. Movement samples are stored as absolute numpad directions and
mirrored by facing; `detect_special` matches `QCF`, `DP` and `QCB` backwards
through the collapsed history, with Shoryuken checked before Hadouken because
their patterns overlap. The mini fireball is a dedicated `FIREBALL` bit
(`F`/`H`) rather than a motion: `Fighter.interpret` queues `mini_hadouken`
directly, so QCF + kick is back to the hadouken. That bit is part of
`ATTACK_BITS`, which is what keeps the network's missing-input fallback from
replaying it. The move reuses the hadouken pose and shares its voice clip.

## Network

```mermaid
sequenceDiagram
    autonumber
    participant H as Host (authority)
    participant G as Multicast group
    participant C as Client

    Note over H,G: Discovery — each peer announces every 0.5 s (TTL 1)
    H->>G: Discovery(name, session, fingerprint)
    G->>C: Discovery
    C->>G: Join(fingerprint)
    G->>H: Join
    H->>G: JoinAck(slot=1)
    G->>C: JoinAck
    C->>G: Ready
    G->>H: Ready
    H->>G: Start(start_tick, input_delay=3)
    G->>C: Start

    Note over H,C: Match running — host simulates at 60 Hz, snapshots every 2 ticks
    loop Every tick
        C->>G: InputBatch(ticks = est+delay … est+delay+2, mask)
        G->>H: InputBatch
        H->>H: inputs[tick] → Match.step → MatchSnapshot
        H->>G: Snapshot(tick, MatchSnapshot)
        G->>C: Snapshot
        C->>C: restore() if tick is new, else advance_animations()
    end

    loop Every second
        C->>G: Ping(seq, client_time)
        G->>H: Ping
        H->>G: Pong(seq, client_time, host_time, host_tick)
        G->>C: Pong → RTT
    end

    Note over H,C: Any silence > 5 s → disconnected on both sides
```

* The host runs the only simulation; the client restores snapshots (every two
  ticks) and cannot decide hits. Each snapshot is applied **once** (tracked by
  tick): re-applying it would re-force the fighter FSM and restart animations.
  `Match.restore` restores `anim.elapsed` verbatim from the snapshot, otherwise
  an attack would render only its first frame and idle would never advance.
  Between snapshots the client calls `Match.advance_animations()`, which ticks
  sprite animation without touching combat or movement — the client does not
  simulate, but it still has to play looping animations. Projectiles carry
  their `move_id`, so the client resolves the right spec (a mini fireball stays
  mini); wire version 3 covers that field.
* **No pausing in network matches.** Pausing skips `driver.advance`, which
  stops `poll()`; the peer then looks silent and the disconnect timeout fires.
  `FightScene` keys this off its own `role`, not `config.mode`, because menus
  can leave that field stale.
* **Input routing** — the host reads player 1's key map (WASD) and the client
  reads player 2's (arrows); `NetworkDriver.player` decides which. The scene
  adopts the driver's `KeyboardState` rather than creating its own, otherwise
  events land in one object while the controller reads another. There is no
  rollback: a late snapshot shows as a brief step in motion rather than a
  re-simulated correction.
* Inputs are labelled with the tick they apply to. The host delays its own input
  by the same three ticks and schedules remote input into a tick-indexed map.
  Every packet is validated against a tick window before it can affect state:
  inputs must fall in `[current, current + INPUT_LOOKAHEAD_TICKS]`, and a
  snapshot must be strictly newer than the last accepted one. Counters
  (`stale_snapshots`, `rejected_inputs`, `stale_pongs`,
  `incompatible_packets`) expose how often each rule fired.
* A missing input holds movement/guard but strips attack bits, so a lost datagram
  cannot replay a punch; five seconds of silence ends the session.
* Discovery carries a rules fingerprint; incompatible peers are listed as such
  instead of being joinable. Only the lower peer id initiates a join, which makes
  the host election deterministic.
* The **session id is created once**, by `DiscoveryService`, and announced. The
  host adopts that same id when it accepts a join (`HostSession(session_id=...)`)
  and the client takes it from the peer record. Both sides drop any packet whose
  session differs, so regenerating the id on either side silently kills the
  match — there is exactly one source for it.
* Ping/pong measures **RTT only**. Input ticks are estimated from snapshot
  arrival plus elapsed wall-clock, not from a synchronised clock offset.
* All traffic is bounded (1200 bytes), typed (msgspec MessagePack) and validated
  on version/session before touching state.

### Wire format

Every packet is one tagged `msgspec.Struct` encoded with msgspec's own
MessagePack encoder — no JSON, no hand-rolled nested blobs:

```
Message(type, version, session, sender)          envelope on every packet
  Discovery(name, fingerprint, role, port)
  Join(fingerprint, name)        JoinAck(slot, fingerprint, rules)
  Ready()                        Start(start_tick, input_delay, ...)
  Ping(sequence, client_time, host_tick)
  Pong(sequence, client_time, host_time, host_tick)
  InputBatch(ticks[], masks[])   Snapshot(tick, state=MatchSnapshot)
  Rematch()                      Leave(reason)
```

`Snapshot.state` is a `MatchSnapshot` Struct, so a single `Encoder.encode` call
serialises the whole tree and a single `Decoder.decode` validates it back into
typed objects — the snapshot is never byte-wrapped inside another payload. A
snapshot with two fighters measures ~500 bytes, well under the 1200-byte budget;
an oversized message is refused at encode time.

### Resilience

| Failure | Handling |
| --- | --- |
| Wrong wire version | `supported()` gate in `_incoming`; packet counted in `incompatible_packets` and dropped. Peers on another version are hidden from discovery. |
| Different rules/assets | Discovery fingerprint mismatch → peer listed but not joinable. |
| Foreign session | Session id filter drops it before decoding reaches the simulation. |
| Own packets (multicast loopback) | Sender id filter. |
| Malformed / truncated packet | Typed decode raises; the packet is skipped, never partially applied. |
| Oversized packet | Rejected before decode (`MAX_PACKET_BYTES`). |
| Lost input | Three-tick redundancy plus `tick + delay` scheduling; a missing tick holds movement/guard but strips attack bits so a punch never replays. |
| Past-tick input | Rejected: a tick the simulation has already stepped cannot be applied retroactively. |
| Input labelled implausibly far ahead | Rejected outside `[current, current + INPUT_LOOKAHEAD_TICKS]`, so a bogus tick cannot grow the queue forever. |
| Duplicate / stale input | `remote_inputs` is tick-keyed with `setdefault`, so a resend cannot overwrite an accepted value. |
| Late or duplicated snapshot | Rejected unless strictly newer than the newest accepted tick; applying an older one would rewind the client and corrupt the host-tick estimate. |
| Out-of-order pong | Rejected unless its sequence is newer, so a late reply cannot regress the RTT. |
| Unbounded queues | Tick maps are pruned 30 ticks behind the simulation. |
| Snapshot flood | Receive is capped per poll and messages are priority-sorted (control/inputs before snapshots). |
| Peer silence | `PEER_TIMEOUT` (5 s) → `disconnected`, surfaced to the scene. |


## Testing map

| Suite | Covers |
| --- | --- |
| `tests/test_core.py` | input sanitising, edges, motion both facings, FSM guards, observer, commands |
| `tests/test_collision.py` | hull, SAT, GJK vs reference, CCD (including a tiny fast projectile with no end-pose overlap), broad phase vs brute force, role filtering |
| `tests/test_gameplay.py` | countdown, damage, guard, fireballs (big and mini, including the swept hit), jump, KO/round flow, time-over, determinism, snapshot round-trip, CPU legality/reproducibility, asset metadata, high-attack and medium-kick hitbox heights and the crouch art |
| `tests/test_network.py` | protocol framing/limits, discovery lifecycle, handshake, input delay, missing-input policy, snapshots, clock ping |
| `tests/test_app.py` | menu flow, keyboard fireball bindings, CPU fight through the fight scene, host/client scene sync with snapshots |
| `tests/test_engine.py` | letterbox fit math (aspect ratio, bars, small windows), bitmap-font metrics and headless draw recording |
| `tests/test_bevy_engine.py` | Bevy logical-key coverage and the hosted-loop hand-off (`hosts_loop`, one tick + one render per hosted frame, quit) |
| `tests/test_audio.py` | cue loading, idempotent music switching, round-call order, win/lose phrases, volume settings, phase/announcer/voice cues, scene music wiring |

`tools/network_smoke.py` complements the in-memory tests with real multicast
sockets.
