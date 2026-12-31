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

## Latest Verified Milestone · Stage 12 v1

- **Solid Walls, Curved Undulating Ground, Foot-Blasting Landmines & Non-Linear Gauntlets (`human_fly/terrain_arena.py`, `human_fly/flywire_dac_vision.py`, `scripts/build_flywire_s4_viewer.py`, `web/viewer/viewer.js`):** Upgraded the physical MuJoCo/Warp arena to `model_arena_s12.mjb` (`nq=163, nv=151, nmocap=115, nbody=207`) with `28` smooth continuous low-friction solid wall segments (`WALL_COUNT=28`), `24` pitched/cambered curved-ground slabs (`RAMP_COUNT=24`, Mode 5 in `ArenaWarpCurriculum` with exact tilted-plane analytical height in CPU & GPU look-down heightmaps), `6` armed landmines (`LandmineController.step_multibody()` delivering `+980 N` up / `320 N` radial directly to the triggering foot body plus `+560 N` up / `340 N` radial to pelvis over `5` ticks with `+6.0` score penalty), `3` dynamic rollers, curved-arc mid-range obstacle steering (`1.5..4.6 m`), solid-walled unavoidable step-over chutes (`unavoidable=True`), and multi-turn non-linear gauntlets (`[G2]` L-turn + curved hill + unavoidable chute + low bar; `[G3]` S-curve banked hills + stairs + walled chute + swatter).
- **Stage 12 Binary-DAC & Autonomous Vision (`out_flywire_dac_s12_v1b/dac-best.pt` -> `s12_winner/vision-s5p2-best.pt` `soup_v1b_s11b_45`, SHA-256 `d7456adee16a...`):** Matched-gain (`1.6/1.0/3.5`) `out_flywire_dac_s12_v1b` achieves `det_surv = 0.9805`, `det_zero_fall_surv = 0.7313`, `det_step_over_toe_z = 0.328 m`, `det_roll_clear = 0.250` (`2.3x` Stage 10/11), `det_getup_rate = 0.893`, and `det_walk_st_asym = 3.6%`. Paired with the sharp `batch=1024` upstream STE vision head (`val_hub_mae = 0.0748`, `yaw_mae = 0.1788`), local bit-exact Ryzen CPU screening selects `soup_v1b_s11b_45` (`45% s12_v1b + 55% s11_v5b`): **`9/14` full-horizon autonomous vision courses survive with `8` clean finishes, only `1` landmine triggered across all 14 courses, `28` waypoints, and `+178.6 m` total** — including zero-fall full finishes on **`[B2]` curved cambered hills (`23.66 s`, `+17.91 m`, `3/3` wps)**, **`[G1]` solid-walled full obstacle course (`29.94 s`, `3/3` wps)**, **`[C2]` solid-walled loose rock scree (`37.80 s`, `2/2` wps)**, `[A1]–[A3]`, `[B4]` (`0` mines), `[C3]` knockdown get-up, plus **`[G3]` non-linear S-curve marathon (`50.00 s`, `fell=None`, `2/2` rec, `+22.89 m`, `4/5` wps, `0` mines)**. Causal `silence_hubs=True` ablation collapses waypoints from `28 -> 0`. *Honest remaining limitations:* `[B1]` stairs improved from `6.12 s` to `25.68 s` (`2/3` rec, `+6.49 m`) before an unrecovered fall; `[B3]`/`[C1]`/`[G2]` progress partway (`+6.5–7.6 m`) before falling; `[C4]` clears the solid-walled double bar to `+6.14–6.75 m` without snagging but timed out standing up (while sibling candidate `soup_v1b_s11c_70` finished `[C4]` cleanly in `19.62 s` with `0` falls and `roll=True`).
- **Restructured 18-Episode 3D Viewer with Short Demo IDs ([`web/viewer/`](web/viewer/)):** Autonomous Vision courses appear first in 4 themed sections with short referencable IDs (**`[A1]–[A3]`** Core, **`[B1]–[B4]`** Terrain & Step-Over Chutes, **`[C1]–[C4]`** Extreme Rocks/Knockdown/Double-Bar, **`[G1]–[G3]`** Non-Linear Gauntlets), followed by a compact **`[D1]–[D4]`** Scripted Binary-DAC Reference section (`4/4` full `20.00 s` survivals including `dac-09` dive-roll). Renders Three.js solid concrete walls (`obstacles.walls`) and tilted curved-hill ground slabs (`obstacles.ramps`). Verified live in headless Chromium + SwiftShader (`18/18` episodes, `22,530` frames, `0` page/console errors, HTTP `200 OK`) and `44/44` `test-core` unit tests OK. Local review URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s12-v1-20261230/index.html` and `http://localhost:8765/flywire-s12-v1-review-20261230/index.html`.

## Repository Layout

- [`human_fly/`](human_fly/) — Core MuJoCo/Warp environments, `FlyWireDACPolicy`, egocentric vision encoder, exact sagittal mirror-symmetry operators, muscle mapper, and evaluation harnesses.
- [`scripts/`](scripts/) — Multi-axis PPO/AMP teacher training, FlyWire Binary-DAC DAgger distillation, Phase 2 vision training, Three.js viewer builders, and asset exporters.
- [`configs/`](configs/) — Mined FlyWire v783 Binary-DAC circuit topology (`flywire_command_dac_v1.json`).
- [`web/viewer/`](web/viewer/) — Three.js Walking Lab UI and textured FlyWire *Drosophila* head mesh.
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
