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

## Latest Verified Milestone · Stage 11 v1

- **Active Hazard Gaze, 28-D Foveated Look-Down Terrain Sensing & Quiet Standing (`human_fly/terrain_arena.py`, `human_fly/flywire_dac_policy.py`, `scripts/train_flywire_dac_s5.py`):** Added a `24`-D foveated look-down ground heightmap (`6x4` forward foot grid modulated by head pitch `T1_head_neck_FE`) plus a `4`-D active hazard/swatter gaze cue (`EXTRA_SENSORY_DIM=28`), routed through a backward-compatible peripheral `terrain_encoder` into unmodified FlyWire v783 `P -> L_prop -> M` edges (zero modified real synapses) with exact `192`-D sagittal mirror symmetry (`human_fly/axis_symmetry.py`). Paired with matched `1.6/1.0/3.5` arm/shoulder gains and symmetric quiet-standing rewards (`det_stand_quiet_frac = 0.164`), `out_flywire_dac_s11_v5c/dac-final.pt` (`det_surv = 0.9668`, `det_getup_rate = 0.798` strict `0.0 N` [`supine 92.9%`, `side 96.4%`], `det_jog_vf = 1.591 m/s`, `det_jog_flight = 0.273`, `det_walk_stride_T = 1.04 s`) and `v5b` (`det_dac_score = 60.64`, `det_roll_clear = 0.286` [`2.7x` Stage 10], `det_getup_rate = 0.893`) preserve strong hub causality (`silence_hubs=True` collapses `det_jog_vf` `1.591 -> 0.109`, `det_roll_clear -> 0.0`, `det_walk_arm_corr -> -0.097`).
- **Full-Course Obstacle Avoidance, Longer Horizons & Double-Bar Roll (`human_fly/flywire_dac_vision.py`, `s11_winner/vision-s5p2-best.pt` `v5c`, SHA-256 `ad61e970585c...`):** Excluded solid corridor walls from emergency strafe (`vis-06b`/`vis-10`), enabled active avoidance on all `vis-06` landmines/peels with live roller tracking, extended `roll_in_win` (`-0.55 < bar_dx < 1.12`) to prevent mid-air roll cutoffs, and raised course horizons to `28–40 s` with clean `2.0 s` finish-line completion stops (`at_finish`). In bit-exact local Ryzen CPU closed-loop autonomous vision (`val_hub_mae = 0.0764`), **`8/11` full-horizon courses pass (`10/11` at `20 s`, beating apples-to-apples Stage 10 baseline `7/11` with `vis-10=False`) with `0` landmines triggered across all 11 courses** (`vis-01..04` all zero-fall finishes, `vis-06` finishes `3/3` wps with `0` mines, `vis-07` `2/2` strict `0.0 N` recoveries, `vis-08` rough rock field fixed to full `40.0 s`, `vis-10` corridor double-bar roll `32.0 s` `0` falls `bar_clear_pass=True` `min_up=-0.68`). Causal `silence_hubs=True` ablation collapses total autonomous forward progress across all 11 courses by **`97.4%`** (`+130.12 m -> +3.33 m`, `0` finishes). *Honest remaining limitation:* `vis-05` tripped at `6.12 s` on the steeper `10 cm` stairs.
- **Interactive 3D Viewer with Prev/Next & Episode Grid Modal ([`web/viewer/`](web/viewer/)):** Lazy-loaded Three.js Walking Lab replay suite (`20` episodes `dac-01..09` + `vis-01..10`, `24,919` frames, `4.74 MB` initial HTML + streamed gzipped `episodes/*/run.json.gz`; **`19/20` full-horizon survivals/completions**, including **`9/9` scripted DAC** [`dac-01` quiet stand -> walk -> jog -> stand `0` falls, `dac-09` dive-roll `0` falls] and **`10/11` autonomous vision** including `vis-09` zero-fall finish `35.72 s` and `vis-08` `40.00 s`). Added `◀ Prev` / `Next ▶` buttons and a `▦ All runs` Popup Episode Grid Modal (grouped cards, live search, status filters, `[`/`]`/`G` shortcuts, `?ep=<slug>` deep-linking). Verified in headless Chromium + SwiftShader (`20/20` episodes, `0` page/console errors). Local review server URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s11-v1-20261230/index.html` and `http://localhost:8765/flywire-s11-v1-review-20261230/index.html`.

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
