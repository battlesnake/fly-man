# Human Fly

A simulated 700-muscle human body controlled through unmodified synaptic pathways from the adult *Drosophila* whole-brain connectome (**FlyWire v783**).

Each simulation tick drives the full MS-Human-700 biomechanical model (`86` `qpos`, `85` `qvel`, `37` independent skeletal DOFs, `700` Hill-type muscles) in MuJoCo and MuJoCo-Warp using real FlyWire connectome connectivity rather than an unconstrained MLP stand-in.

## Stage 5 Architecture · Interior-Trigger Binary-DAC + Vision

Implemented in [`human_fly/flywire_dac_policy.py`](human_fly/flywire_dac_policy.py), [`human_fly/flywire_dac_vision.py`](human_fly/flywire_dac_vision.py), and [`configs/flywire_command_dac_v1.json`](configs/flywire_command_dac_v1.json):

```text
  128-D Egocentric Vision ──▶ S (512) ──▶ L_pre ──▶ U (24 binary {0,1} triggers)
                                                           │  (unmodified FlyWire, 0 cross-axis synapses)
                                                           ▼
  Proprioception P (2304+378) ──▶ L_prop ──▶ M ◀── L_post ◀── H (4 axis hubs: fwd, lat, turn, height)
                                             │
                                             ▼
                                        700 Muscles
```

- **Interior Trigger Set (`U`, `24` neurons):** `6` binary `{0, 1}` triggers per axis (`h_fwd`, `h_lat`, `h_turn`, `h_height`), mined from unmodified `signed_counts.npz` / `incoming_l2.npz`. Either driven optogenetically (`optogenetic_clamp=True`) or fired autonomously by upstream vision (`S -> L_pre -> U` using binary straight-through estimation).
- **Zero-Crosstalk Axis Hubs (`H`, `4` integrators):** Pure unmodified FlyWire synapses convert binary trigger spikes into continuous 4-axis locomotion commands (`h_a = tanh(gain_a * W_uh u)`), then expand through `H -> L_post -> M`.
- **Fast Proprioceptive Reflexes (`P -> L_prop -> M`):** Processes `2304`-D body state plus `378`-D causal temporal deltas (`1`-tick + `100 ms` EMA) through 2 FlyWire hops to maintain balance and recover from fly-swatter hits without routing command inputs through `P`.

## Latest Verified Milestone · Stage 15 v1 + Live 50 Hz Interactive Browser Player

- **Stage 15 · Supervised Postural Shunt (`P -| H`), GPU Mine Avoidance, Full-Body Mines, Cinematic 2.5 s Sarlacc Swallow, `[P5]` Devious Hazard Combos, `[G4]` 60s Multi-Path Labyrinth & Ice/Sand Surface Patches ([`human_fly/terrain_arena.py`](human_fly/terrain_arena.py), [`human_fly/arena_rollout.py`](human_fly/arena_rollout.py), [`human_fly/flywire_dac_vision.py`](human_fly/flywire_dac_vision.py), [`human_fly/flywire_dac_policy.py`](human_fly/flywire_dac_policy.py), [`scripts/train_axis_loco_teacher.py`](scripts/train_axis_loco_teacher.py), [`scripts/train_flywire_dac_s5.py`](scripts/train_flywire_dac_s5.py), [`web/viewer/viewer.js`](web/viewer/viewer.js)):** Added explicit fallen-posture supervision (`0.05 * BCE(g_shunt, upright_mask)`) on `postural_shunt` (lifting prone get-up from `57.1%` -> `71.4%` full-eval / `78.6%` training eval), boosted straight stairs to `50%` of arena training (`Mode 1 = 26%`, `Mode 6 = 24%`), added GPU floor-mine `+0.18 m` look-down heightmap spikes + `-10.0` foot penalty, enforced zero floor-hazard overlaps (`validate_no_hazard_overlaps`) across all 20 scenarios, added `roll_exit_stand` transition reward on `--roll-specialist` (tripling specialist `det_roll_clear` `0.088 -> 0.265`), upgraded floor landmines to **full-body detonation** across `13` body parts (pelvis/torso/head/hands/femurs/tibiae/feet) with world-rotated directional `blast_dir`, added a **2.5 s (`125`-tick) cinematic Sarlacc swallow animation** (6 tentacles wrapping inward, chomping beak/teeth, sand burst, real floor drop), walled+mined `[G3]`, added **`[P5]` Devious Hazard Combos** (Pit+Mine lateral-blast channel, Roller+Side-Pit+Front-Pit diagonal trap, Wall-Mine→Sarlacc) and **`[G4]` 60s Multi-Path Labyrinth**, and implemented **`SurfacePatchController`** (`thick_ice`, breakable `thin_ice` with shatter + buoyancy + rim climb-out, `sand`, and sinking `quicksand`) with Three.js visuals.
- **Stage 15 Pure Winner (`s15_winner/vision-s5p2-best.pt` = pure `s15_v1`, SHA-256 `63c4f9747618...`, zero Stage 14 blending):** `out_flywire_dac_s15_v1` achieves **`det_roll_clear = 17.9%`** (up from Stage 14's `14.3%`), **`det_getup_rate = 81.0%`** full eval (`89.3%` supine, **`71.4%` prone** vs Stage 14's `57.1%`, `82.1%` side; peaked `85.7%` / `78.6%` prone in training), `det_step_over_toe_z = 0.294 m`, and `100%` survival across push/crouch/strafe/turn/step-over/roll. Local bit-exact evaluation across all **20** autonomous vision courses (`[A1]–[G4]`, `val_hub_mae = 0.0436`) achieves **`12/20` full finishes (`10` zero-fall + `2` recovered), `+175.0` total course score** (up from Stage 14's `+137.4`), **`51` waypoints** (up from `42`), and **`+267.8 m`** (up from `+237.5 m`), including perfect `+30.0` zero-fall, zero-mine finishes on **`[C2]` loose-rock scree + 2 early mines (`19.56 s`)**, **`[P2]` Sarlacc gauntlet (`17.70 s`)**, and **`[P5]` Devious Hazard Combos (`22.00 s`, `5/5` wps, `+18.14 m`)**, plus zero-fall **`[G1]` (`26.16 s`, `+25.8`)**, `[A1]–[A3]`, `[B2]`, `[P1]`, `[P3]`, recovery finishes on `[B4]`/`[C3]`, and big distance gains on `[B1]` (`+9.37 m`), `[B3]` (`+12.53 m`), and walled+mined `[G3]` (`43.02 s`, `4/5` wps, `0` mines, `+22.81 m`). Causal `silence_hubs=True` ablation collapses finishes `12/20 -> 0/20`, waypoints `51 -> 0`, and displacement `+267.8 m -> +6.7 m` (`-97.5%`). *Honest remaining limitations:* `[B1]` stairs full completion, consistent local `[C4]`/`[D4]` roll-exit-to-stand, `[P4]`/`[G4]` full 60s labyrinth completion, and GPU locomotion training on the newly built Ice/Thin Ice/Sand/Quicksand patches (next in Stage 16).
- **24-Episode 3D Replay Viewer (`80 MB` lazy gzipped bundle, `26,506` frames, `4.8 MB` initial HTML):** `15/24` full-horizon survivals / clean completions (`12/20` autonomous vision + `3/4` scripted Binary-DAC `[D1]–[D3]`). Verified live in headless Chromium + SwiftShader (`24/24` episodes, `0` page errors, HTTP `200 OK`) and `48/48` `test-core` unit tests OK. Local review URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s15-v1-20270102/index.html` and `http://localhost:8765/flywire-s15-v1-review-20270102/index.html`.
- **Live 50 Hz Interactive Browser Fly-Man Player ([`scripts/play_live_flyman.py`](scripts/play_live_flyman.py), [`web/play/`](web/play/)):** Real-time 50 Hz MuJoCo + Stage 15 FlyWire Binary-DAC server streaming 81-body poses, 24-bit trigger LEDs, and dynamic hazards over WebSocket (`ws://localhost:8767`, `~10.3 ms/tick`) to a Three.js client (`http://localhost:8766/`). Drive Fly-Man directly via `WASD` + `Shift` (jog/run) + `C`/`Ctrl` (crouch) + `E` (dive-roll) + `Space` (step-over) + `F` (fly-swatter strike) + `V` (autonomous vision autopilot toggle) + mouse orbit across **9 live arenas** — including **Arena 9: Thick Ice, Breakable Thin Ice, Soft Sand & Quicksand + Full-Body Floor Mines**. Build client bundle with `npm --prefix web/viewer run build:play` and launch with `.venv/bin/python scripts/play_live_flyman.py --ckpt <ckpt.pt>`.

## Repository Layout

- [`human_fly/`](human_fly/) — Core MuJoCo/Warp environments, `FlyWireDACPolicy`, egocentric vision encoder, exact sagittal mirror-symmetry operators, muscle mapper, and evaluation harnesses.
- [`scripts/`](scripts/) — Multi-axis PPO/AMP teacher training, FlyWire Binary-DAC DAgger distillation, Phase 2 vision training, Three.js viewer builders, live 50 Hz interactive player server, and asset exporters.
- [`configs/`](configs/) — Mined FlyWire v783 Binary-DAC circuit topology (`flywire_command_dac_v1.json`).
- [`web/viewer/`](web/viewer/) & [`web/play/`](web/play/) — Three.js Walking Lab replay viewer, live 50 Hz interactive player UI, and textured FlyWire *Drosophila* head mesh.
- [`tests/`](tests/) — Unit tests covering connectome wiring, exact `2304`-D / `378`-D / `700`-muscle symmetry, DAC policy sparse/dense parity, vision STE, and fall tracking.
- [`docs/`](docs/) — Detailed experimental logs, architecture notes, and biomechanics design docs.

## Verification & Docs

Run active Stage 4–10, muscle-mapper, arena, and symmetry unit tests (confined via `Makefile` / `scripts/run_confined.sh` with `aira confine`):

```bash
make test-core
```

Further documentation:
- [Detailed experimental progress](docs/progress.md)
- [Current status](docs/status.md)
- [Biomechanics & recovery notes](docs/biomechanics-recovery.md)
- [Viewer usage guide](docs/run-viewer.md)
- [Stage 0 setup & reproduction](docs/stage0-reproduction.md)
- [Working instructions & GPU rules](AGENTS.md)

**Research & Artifact Rules:** All learned motor control routes through the FlyWire connectome; large checkpoints, recordings, and viewer HTML bundles live under gitignored `artifacts/` or `/home/mark/tmp` and are never committed to Git. Follow [AGENTS.md](AGENTS.md) for AIRA resource limits and GPU rules.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

Third-party assets and external datasets remain under their respective licenses — in particular, [`web/viewer/fly-head-mesh.json`](web/viewer/fly-head-mesh.json) is derived from `TuragaLab/flybody` under Apache-2.0 ([`web/viewer/FLYBODY-LICENSE.txt`](web/viewer/FLYBODY-LICENSE.txt)).
