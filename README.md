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

## Latest Verified Milestone · Stage 13 v1

- **100% Yaw-Invariant Proprioception, 48-D Tactile/Golgi/CX Memory, Wall-Mounted Mines, Bottomless & Sarlacc Pits ([`human_fly/flywire_dac_policy.py`](human_fly/flywire_dac_policy.py), [`human_fly/terrain_arena.py`](human_fly/terrain_arena.py), [`human_fly/flywire_dac_vision.py`](human_fly/flywire_dac_vision.py), [`web/viewer/viewer.js`](web/viewer/viewer.js)):** Rotates all `30` world-space root/landmark proprioceptive channels into heading-local ego frame (`to_yaw_invariant_raw`, `yaw_invariant_prop=True`) with `30%` stochastic linear-velocity dropout during DAgger training, so heading sensitivity comes strictly from vision. Expands sensory input from `28 -> 48` dims (`24`-D look-down heightmap with chasm/Sarlacc depth drops + `4`-D hazard gaze + `12`-D ego-frame foot contact loads + `4`-D hand loads & Golgi extensor tension + `4`-D `~2.5 s` Central-Complex hazard memory) with exact sagittal mirror symmetry. Adds `72%` non-flat roughness-scaled training (`[0.45, 1.55]`), uneven-terrain `0.0 N` get-up (`100%` in `2.64 s` specialist), wall-mounted corner mines (`[G2]`, `[P3]`), real open bottomless chasms (`[P1]`), interactive tentacle-grabbing Sarlacc pits (`[P2]`), and 3-tier pace/time-target course scoring (`careful` / `casual` / `reckless`).
- **Stage 13 Yaw-Invariant Binary-DAC & Autonomous Vision (`out_flywire_dac_s13_v1b` -> `s13_winner/vision-s5p2-best.pt` `soup_3way_35_65`, SHA-256 `82ec0e814539...`):** `out_flywire_dac_s13_v1b` achieves `det_surv = 0.9727`, `det_push_surv = 1.0` (`92.9%` zero-fall), `det_frontal_jab_zf = 0.7857`, `100%` turn/crouch/strafe survival, and `0.493` L/R COM balance under 100% yaw-invariant proprioception. Paired with the sharp `batch=1024` upstream STE vision head (`val_hub_mae = 0.0787`), local bit-exact winner `soup_3way_35_65` (`35% s13_v1 + 42.25% s13_v1b + 22.75% s12_v1b`) scores **`9/17` no-unrecovered-fall (`+46.2` course score, `7` finishes, `1` mine total, `34` waypoints, `+200.2 m`)** in standalone eval and **`14/21` full-horizon survivals/finishes** (`10/17` autonomous vision + `4/4` scripted DAC `[D1]–[D4]`) in the 21-episode viewer — including clean zero-fall finishes on **`[P1]` Bottomless Pit Ledge (`25.20 s`, `+16.37 m`, `4/4` wps)**, **`[P3]` Wall-Mine Maze Sprint (`23.52 s`, `+15.23 m`, `4/4` wps, `0` wall-mines)**, **`[C1]` Rough Rock Field + 2 Mines (`34.40 s`, `1/1` rec, `0` mines, `+14.13 m`)**, `[A1]–[A3]`, `[B4]`, `[C3]` knockdown get-up, plus **`[P2]` Sarlacc Pit Gauntlet (`20.20 s`, `+9.91 m`, `2/3` wps — clears Pit 1 and fights Pit 2's tentacle pull)**. Causal `silence_hubs=True` ablation collapses finishes to `0/17`. *Honest remaining limitations:* `[B1]` stairs (`+6.25 m`), `[B3]` corridor debris (`+4.35 m`), `[C2]` loose scree (`21.06 s`, `+11.29 m`), `[C4]` autonomous corridor double-bar roll (`+4.08 m`, while scripted `[D4]` succeeds cleanly), and `[G2]`/`[G3]` long gauntlets (`+11.3 m`).
- **21-Episode 3D Viewer with Stage 13 UX & Pit/Sarlacc Visuals ([`web/viewer/`](web/viewer/)):** Adds Section 5 (`[P1]–[P3]` Pits, Sarlacc & Wall-Mine Maze), seamless `Close Chase` left-click+drag auto-switch to `Mouse Orbit` (preserving exact camera pose with `Follow` enabled), `+`/`-` playback speed hotkeys, and Three.js rendering for wall-mounted mines, open bottomless chasms, and animated Sarlacc pits with grabbing tentacles. Verified live in headless Chromium + SwiftShader (`21/21` episodes, `25,383` frames, `0` page/console errors, HTTP `200 OK`) and `45/45` `test-core` unit tests OK. Local review URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s13-v1-20261231/index.html` and `http://localhost:8765/flywire-s13-v1-review-20261231/index.html`.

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
