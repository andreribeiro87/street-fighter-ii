# Street Fighter II — Ryu vs Ken (PyGame / Bevy recreation)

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
uv sync                                   # pygame-ce + msgspec, Python 3.14
uv run street-fighter-ii                  # console script (pygame backend)
.venv/bin/python -m street_fighter_ii     # or a module entry point
.venv/bin/python -m street_fighter_ii --headless --ticks 900

# Bevy (Rust) rendering backend: install the optional extra, then select it
uv sync --extra bevy                      # pulls pybevy==0.3.0rc1
.venv/bin/python -m street_fighter_ii --engine bevy
```

### Command line

| Flag | Meaning |
| --- | --- |
| `--mode cpu\|local\|network` | starting mode (menus can change it) |
| `--difficulty easy\|medium\|hard` | CPU reaction time and aggression |
| `--scale N` | window scale (logical canvas is 384×224) |
| `--engine pygame\|bevy` | rendering backend; `bevy` needs the `bevy` extra (`pybevy==0.3.0rc1`) |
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

Blocking is holding **down + back**. Crouching guard stops low attacks but
loses to jump-ins. Holding back alone walks away from the opponent. Specials
chip a little health through guard. Best of three rounds, 99-second timer.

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
  engine/      abstraction + pygame/bevy/headless backends + game loop
  collision/   hull, broad phase, GJK, SAT, swept SAT (CCD), collision world
  controllers/ keyboard and CPU controllers (both emit InputFrames)
  game/        assets, audio, moves, fighter states, match rules, rendering, scenes
  network/     protocol, multicast transport, discovery, host/client sessions, lobby
tools/         author-time asset pipeline and smoke tests (never imported at runtime)
tests/         unittest suite (headless, no Pygame needed for the core)
```

`PygameEngine` is the only production module that imports `pygame`, and
`BevyEngine` the only one that imports `pybevy`. Everything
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

## Learned AI opponent

A small policy trained with PPO and self-play plays the game. It is **optional**:
nothing in `game/`, `core/` or `network/` imports it, and the game runs unchanged
without torch.

```bash
uv run street-fighter-ii --mode model          # play against it
uv run street-fighter-ii --mode model --checkpoint models/policy.pt
```

| | |
| --- | --- |
| Parameters | **408,210** |
| Observation | 67 floats per frame, 4-frame stack |
| Actions | 17 (movement, guard, throw, jump-ins, fast normals, fireball) |
| Inference | **68 us/tick** — 0.4% of the 16.6 ms frame budget |
| Training | 400 PPO iterations, ~100k steps each, 12 worker processes, ROCm GPU |

### Training curves

Both trainers append one record per iteration to a `.json` beside the
checkpoint, so the curves can be redrawn without retraining:

```bash
uv run python tools/plot_training.py     # -> docs/images/training-*.png
```

**State policy** — 400 iterations. Overall win rate climbs from 54% to ~96% in
about 60 iterations; the worst-archetype curve (red) is the one checkpoints are
selected on, and it is much noisier because a single bad matchup drags it down.
Entropy falls from 2.71 to 2.53 nats (uniform is 2.77), so the policy commits
without collapsing. Steps per iteration fall as episodes get shorter — the agent
is finishing fights faster, not training less.

![State policy training](docs/images/training-state-policy.png)

**Pixel policy** — 150 iterations. Entropy falls further (2.77 → 2.00) because
the CNN has to learn to see before it can act. The auxiliary state-prediction
loss (bottom right) is the training-only head that forces the image encoder to
recover the game state; it drops from 0.015 to 0.010 and is what made the pixel
agent learn at all.

![Pixel policy training](docs/images/training-pixel-policy.png)

### Measured results

Against every strategy a human actually tries, 20 rounds each, on seeds never
used in training (state policy, `--rounds 20`):

| Strategy | Human wins | Damage dealt | Damage taken |
| --- | --- | --- | --- |
| Mash A+D+Z+X | **0/20** | 120 | 320 |
| Mash + walk forward | **0/20** | 136 | 311 |
| Uniform random | **6/20** | 273 | 327 |
| Random bursts (human-like) | **1/20** | 134 | 331 |
| Turtle (hold back) | **0/20** | 0 | 320 |
| Block + punish | **0/20** | 2 | 320 |
| Throw spam | **0/20** | 2 | 320 |
| Jump in | **0/20** | 9 | 320 |
| Walk back + fireball | **0/20** | 15 | 320 |
| Crouch hold | **0/20** | 0 | 305 |
| Mini spam (dump F/H) | **0/20** | 19 | 325 |
| Mini spam walkback | **1/20** | 167 | 339 |

**8 wins in 240 rounds (96.7%)**, reproduced with `tools/benchmark_policy.py`.
The agent now walks in (median close <1s), attacks in range, throws fireballs
only occasionally, and advances through F/H mini-fireball spam (still and
walkback) instead of freezing — no training opponent used to throw the
mini-fireball at all, so `minispam`/`minizone` archetypes were added to the mix.

The pixel policy (20 rounds/strategy) wins **216/240 (90.0%)**: it handles both
F/H probes (1/20 losses each) and beats every structured strategy, but still
loses heavily to uniform random inputs (6/20 wins there) — at 96×56 it cannot
track the fastest projectiles and chaos inputs reliably. Two further training
continuations were tried and rejected for regressing other matchups; 90% with
honest counters is the shipped pixel result, not a claimed guarantee.

Behaviour counters (walk share, far attacks, fireball share, whiffs) are in
`models/benchmark.json` / `models/benchmark-pixel.json`.

### What the game actually is

Measuring the scripted strategies first was what made this work. Three findings
changed the design:

* **Throws are unblockable** (22 damage, 2-frame startup). Holding back loses
  0-320 to throw-spam.
* **Jump-ins beat blocking**, blocking beats throws, and throws beat jump-ins —
  a real rock-paper-scissors triangle, so no fixed strategy is unbeatable.
* **`aggr` beats every fixed strategy 8/8**, including jump-in, throw-spam and
  blocking. It only loses to itself, which is why it is the bar the policy is
  scored against.

### Four bugs that were hiding the result

Each of these made the policy look worse than it was, or made a broken policy
look good:

1. **Greedy decoding was broken.** The evaluator took `argmax`, but the policy
   was trained by sampling and its distribution stays fairly flat (entropy 2.55
   of a possible 2.77). Argmax picked a 6-damage poke and won 0/10; sampling won
   10/10. The evaluator now samples by default, with `--greedy` to opt in.
2. **`MAX_TICKS` truncated real matches.** A best-of-three can need 18,720 ticks
   (three 99-second rounds plus countdowns); the cap was 7,200. This showed up as
   "KO 100%, win 0%" — the agent won rounds and was cut off before the match
   resolved.
3. **The reward was dominated by the time penalty.** Over a 1,700-tick episode
   the penalty was 0.85 while a heavy hit was 0.1, so the only learnable signal
   was "end the episode sooner". Damage is now scaled 10x and the win bonus is 5.
4. **The action set had no jump-in.** `UP|HK` jumps straight up and lands
   nothing; a jump-in needs `UP|RIGHT|HK`. Without it the policy could not beat a
   blocking opponent at all.

### The pixel policy

A second agent plays the same game from **rendered frames only**. It never reads
the simulation: the match is drawn into a headless surface, downscaled to 96x56,
and the last four frames go to a CNN.

```bash
uv run street-fighter-ii --mode pixels
```

| | |
| --- | --- |
| Parameters | **463,217** inference (479,922 with the training-only state head) |
| Input | 4 frames x 96x56 RGB = 12 channels |
| Actions | 16 (same set as the state policy) |
| Inference | **704 us/tick** — 4.2% of the frame budget |
| Training | 150 PPO iterations, ~50k steps each, 12 workers rendering in parallel |

Measured over 30 rounds per opponent on seeds never used in training:

| Opponent | Win rate | KO rate | Mean health |
| --- | --- | --- | --- |
| `aggr` | **93%** | 100% | +105 |
| `throw` | **100%** | 100% | +158 |
| `jump` | **100%** | 100% | +154 |
| `block` | **100%** | 100% | +160 |
| `random` | **100%** | 100% | +148 |

It is slightly weaker than the state policy (93% vs 100% against `aggr`), which
is expected: it has to learn to see before it can learn to fight.

#### What it took to make pixels work

Four problems, each found by measurement:

1. **Global average pooling made the agent blind.** `AdaptiveAvgPool2d(1)`
   discards *where* things are, which is the one thing this task needs. The
   feature vector was constant to within 0.0001 across completely different
   frames. Replacing it with a 4x6 spatial grid fixed it.
2. **The ReLU stack died.** Without BatchNorm only 10% of conv2 and 8% of conv3
   units were active. BatchNorm after every convolution brought them to 40-55%.
3. **The reward signal was too sparse to learn vision from.** After 20 iterations
   the actor was still uniform (entropy 2.75 of 2.77) while the critic learned
   normally. The fix is a **training-only state-prediction head**: the CNN must
   recover the 65-float state vector from the image, which forces it to learn to
   see. The head is dropped at inference, so the deployed agent still sees
   nothing but pixels — the state is a teacher, not a crutch.
4. **Monte-Carlo returns carried no per-action credit.** The terminal bonus is
   ±5 while a hit is worth ~1, so within an episode the return was almost
   constant (std 1.14, min/max exactly -5/+5). GAE(λ=0.95) bootstraps from the
   critic at every step and gives a usable per-step signal (std 0.43).

Two performance fixes were also needed: frames are kept as `uint8` numpy arrays
rather than Python float lists (converting 16,128 values per tick cost 1,679 us,
seven times the convolution itself), and the training batch stays `uint8` until
each mini-batch (a 52k-step batch is 3.4 GB that way and 13.4 GB as float32).

### Why you could beat it before

Three bugs, each of which made the AI look far worse than it was. The first one
is the reason mashing A+D+Z+X worked:

1. **The title menu overwrote `--mode model`.** Picking any menu entry set
   `config.mode` back to `cpu`, so launching with the flag and then choosing
   "1 player" silently gave you the *scripted CPU*, not the learned policy. That
   CPU loses 20/20 to mashing on `easy` and 19/20 on `medium` — exactly the
   symptom. The menu now has an explicit "1 player vs AI (learned policy)" entry
   and no longer clobbers the flag.

2. **The policy saw the match from the wrong side.** `encode()` always wrote
   fighter 0 as "self", but the AI plays as player 1. It saw the human as
   itself, so it walked the wrong way and attacked in the wrong direction. The
   same policy won **10/10 as player 0 and 0/10 as player 1** against an
   identical opponent. `encode(match, player=...)` now mirrors the view, and
   training alternates seats so the policy learns both.

3. **The guard was invisible.** `blocking` is a reaction flag the simulation
   only sets while the opponent is mid-attack, so it read `False` on every tick
   the agent was merely holding back. The agent could not tell that guarding was
   doing anything, blocked on 3% of ticks, and lost 19/20 to block-and-punish.
   The observation now carries `holding_back`, the thing the agent actually
   controls.

Two more fixes came out of the same investigation: the training opponent set
was all aggressive melee (so zoning and turtling were never seen — the agent
lost 20/20 to a fireball player), and the checkpoint metric selected on one
favourite archetype rather than the worst one.

### Why not a world model

The first attempt was a JEPA world model with latent planning. It predicted well
(1-step latent MSE 0.65x the persistence baseline, state probe MSE 0.0047) but
could not win a round, for a measurable reason: **damage is a 0.8% event**, so a
mean-squared-error objective learns to predict "no damage", which is right 99% of
the time. A 200k-parameter probe reached only 2.9% precision at detecting a hit.
PPO optimises winning directly, so it never has to predict damage — it just gets
punished for not dealing it.

The world-model code is still in `src/street_fighter_ii/ai/` (`world_model.py`,
`planner.py`) and its tools still run, but the policy is what ships.

### Training

```bash
uv run python tools/train_policy.py --iterations 400 --episodes 24 --workers 12
uv run python tools/benchmark_policy.py --rounds 40            # state policy
uv run python tools/benchmark_policy.py --pixel --rounds 10    # pixel policy
```

Training needs torch. On this machine the GPU is a Radeon 8060S (gfx1151):
`rocm6.4` wheels segfault on it, so the nightly `rocm7.2` build is used, and the
project runs on Python 3.14 so one venv serves both the game and training.

Two performance notes worth keeping: the simulation is pure Python and cannot be
vectorised on the GPU, so training runs episodes in worker processes (11.5k
steps/s across 12); and each worker must call `torch.set_num_threads(1)`, because
otherwise every worker spawns a BLAS thread per core and the pool ends up 7x
*slower* than a single process.

## Limitations

* Ryu and Ken only; no super moves, bonus stages, endings or arcade ladder.
  Only their themes and the `shoto`/`male` voices are used; the rest of the
  supplied soundtrack belongs to absent characters and modes.
* A draw round has no announcer call, and audio volumes are session-only: no
  settings file is written, so they reset on restart.
* The `--engine bevy` backend renders through Bevy's sprite pipeline, so it
  needs a GPU and the `bevy` extra; it also plays no audio yet (Bevy decodes
  wav/ogg, while the streamed music is mp3). The sprite sheet is 1549x12116,
  which fits the 16384-texel limit of current Metal/Vulkan GPUs but would
  need slicing on older hardware.
* Frame data and hitboxes are authored recreation values, not extracted ROM
  data; animation-to-band mapping is curated from the sheets and may not match
  every arcade frame.
* Trusted-LAN multiplayer: no authentication or encryption, one client per host,
  three-tick input delay, authoritative snapshots every two ticks rather than
  rollback; expect slight motion stepping on a laggy link.
* Both AIs are trained against scripted opponents and self-play, not against
  humans. The state policy beats every scripted baseline 100% and the game's own
  CPU 60/60; the pixel policy reaches 93-100%. A skilled human will find patterns
  neither has seen.
* The pixel policy sees a 96x56 downscale of the 384x224 canvas. It cannot read
  the timer or the health numbers precisely, only the bars -- which is roughly
  what a player sees, but it is not the full-resolution image.
* Both AIs sample from their policy rather than taking the argmax; argmax is
  measurably worse (0/10 versus 10/10 against `aggr` for the state policy)
  because the distribution stays fairly flat. `--greedy` exists but is not the
  recommended mode.
* `MatchSnapshot` is not a sufficient statistic for the simulation — restoring
  it into a fresh match diverges in 20-36% of transitions, because it omits
  `direction_history`, `hit_victims`, the previous pose and the combo/cancel
  bookkeeping. The network path is unaffected (the host is authoritative), but
  anything that needs an exact state copy must carry those fields too.
