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

## Latest Verified Milestone (Stage 5 v9 · [`9c6e951`](https://github.com/battlesnake/fly-man/commit/9c6e951))

- **Binary-DAC Evaluation (`eval_dac_s5.json`):** `det_dac_score = 13.3002` (collapses to `-16.1067` when hubs are silenced via causal `silence_hubs=True`), `det_push_surv = 0.9487`, `det_surv = 0.7695` (`0.8809` at `it=45`).
- **Airborne Bent-Elbow Jogging:** `det_jog_flight = 0.307` airborne fraction, `det_jog_elb = 1.547 rad`, `det_jog_vf = 1.739 m/s`.
- **Walking Gait:** `det_walk_arm_corr = 0.911`, `det_walk_stride_T = 0.94 s`, `det_walk_foot_fwd_max = 0.247 m`.
- **Phase 2 Autonomous Vision (`S -> L_pre -> U`):** `phase2a_val_hub_mae = 0.0868` driving real-time waypoint slalom, overhead low-bar ducking, and pillar sidestepping.
- **Interactive 3D Viewer ([`web/viewer/`](web/viewer/)):** Three.js Walking Lab replay suite (`14` curated runs, `99.94 MB` `--hide-tendons` HTML bundle, `9/14` full `20.00 s` deterministic survivals) featuring a toggleable textured *Drosophila* head ([`web/viewer/fly-head-mesh.json`](web/viewer/fly-head-mesh.json)), non-clipping fly-swatter impacts, 3D course obstacles, and COM / foot-load telemetry charts.

> **Active Cycle (Stage 5 v10 · in progress):** Training upright walking posture calibration, longer strides, elimination of residual bilateral limp via exact mirror-paired DAgger distillation (`tests/test_axis_symmetry.py`), and stronger arm/shoulder swing during jogging.

## Repository Layout

- [`human_fly/`](human_fly/) — Core MuJoCo/Warp environments, `FlyWireDACPolicy`, egocentric vision encoder, exact sagittal mirror-symmetry operators, muscle mapper, and evaluation harnesses.
- [`scripts/`](scripts/) — Multi-axis PPO/AMP teacher training, FlyWire Binary-DAC DAgger distillation, Phase 2 vision training, Three.js viewer builders, and asset exporters.
- [`configs/`](configs/) — Mined FlyWire v783 Binary-DAC circuit topology (`flywire_command_dac_v1.json`).
- [`web/viewer/`](web/viewer/) — Three.js Walking Lab UI and textured FlyWire *Drosophila* head mesh.
- [`tests/`](tests/) — Unit tests covering connectome wiring, exact `2304`-D / `378`-D / `700`-muscle symmetry, DAC policy sparse/dense parity, vision STE, and fall tracking.
- [`docs/`](docs/) — Detailed experimental logs, architecture notes, and biomechanics design docs.

## Verification & Docs

Run active Stage 4/5 and symmetry unit tests (outside the read-only sandbox for FlyWire matrix files under `/home/mark/tmp/human-fly/processed`):

```bash
.venv/bin/python -m unittest tests.test_axis_symmetry tests.test_flywire_command_dac tests.test_flywire_dac_policy tests.test_flywire_distill_s4 tests.test_roll_fall_tracker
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
