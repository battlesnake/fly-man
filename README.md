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

## Latest Verified Milestone · Stage 6 v1

- **3-Expert Arena Teacher (`out_axis_loco_v13_fused/axis-best.pt`):** Combined slow-walk/stand, upright long-stride walk/turn/strafe, and vigorous jog experts trained in the unified `nq=100, nv=97, nmocap=14` MuJoCo + Warp arena (`det_surv = 0.9746`, `det_push_surv = 0.9762`, `det_crouch_surv = 1.0`, `det_walk_foot_fwd_max = 0.239 m`, `det_walk_stride_T = 0.94 s`, `det_walk_st_asym = 0.002`, `det_walk_com_frac_l = 0.494`, `det_walk_arm_corr = 0.973`, `det_jog_flight = 0.408`, `det_jog_sh_pitch_min = 35.1°`, `det_jog_hand_amp = 0.515 m`, `det_axis_score = 24.633`).
- **Binary-DAC Evaluation (`eval_dac_s5.json`, `--arena-model --recoverable-falls --no-mirror-augment`):** `det_dac_score = 34.2304` (collapses to `-5.3561` when hubs are silenced via causal `silence_hubs_ablation`), `det_surv = 1.0` (`det_recoverable_falls = True`, `det_fall_penalty = 0.884`), `det_crouch_pz = 0.683`, `det_walk_st_asym = 0.019`, `det_walk_com_frac_l = 0.449`, `det_walk_arm_corr = 0.881`, `det_jog_vf = 1.583`, `det_jog_flight = 0.37`, `det_jog_sh_pitch_min = 59.2°`, `det_jog_hand_amp = 0.536 m`, `det_jog_elb = 1.604 rad`.
- **Stage 6 Arena, Recoverable Falls & Staged Bar-Ducking (`S -> L_pre -> U`):** Added unified stairs, wooden curbs, slick `0.025`-friction banana peels, pressure landmines, and free-joint rollers ([`human_fly/terrain_arena.py`](human_fly/terrain_arena.py)), `6.0 s` non-terminating fall recovery grace + penalty (`RecoverableFallTracker`), smooth pre-crouch deceleration (`dac-04` improved from `4.50 s` fall to full `20.00 s`), and staged bar-approach deceleration (`phase2a_val_hub_mae = 0.0783`; `vis-02-low-bar-duck` improved from `5.58 s` fall to full `20.00 s`, `2/2` waypoints, `under_bar_min_pz = 0.712 m`, `under_bar_max_head_z = 1.294 m`). *Honest limitation:* dedicated flat-supine/prone get-up RL attempts (`out_getup_spec_v1..v3`) stayed at `det_getup_rate = 0.0` without floor-to-stand CMU mocap clips, so prone/supine falls time out after the `6.0 s` recovery window (`vis-04..07`).
- **Interactive 3D Viewer ([`web/viewer/`](web/viewer/)):** Three.js Walking Lab replay suite (`15` episodes `dac-01..08` + `vis-01..07`, `12,985` frames, `110.23 MB` `--hide-tendons` HTML bundle; `6/15` zero-fall `20.00 s` runs including `dac-01, 04, 06, 07, vis-02, vis-03`) featuring one-click + mousewheel playback speed pills (`0.1×..4×`), Stage 6 stairs/curbs/peels/rollers/landmines + fall-recovery markers, a toggleable textured *Drosophila* head ([`web/viewer/fly-head-mesh.json`](web/viewer/fly-head-mesh.json)), non-clipping fly-swatter impacts, and COM / foot-load telemetry charts. Local review server URL (when serving `artifacts/` on port `8765`): `http://localhost:8765/flywire-s6-v1-review-20261220/index.html`.

## Repository Layout

- [`human_fly/`](human_fly/) — Core MuJoCo/Warp environments, `FlyWireDACPolicy`, egocentric vision encoder, exact sagittal mirror-symmetry operators, muscle mapper, and evaluation harnesses.
- [`scripts/`](scripts/) — Multi-axis PPO/AMP teacher training, FlyWire Binary-DAC DAgger distillation, Phase 2 vision training, Three.js viewer builders, and asset exporters.
- [`configs/`](configs/) — Mined FlyWire v783 Binary-DAC circuit topology (`flywire_command_dac_v1.json`).
- [`web/viewer/`](web/viewer/) — Three.js Walking Lab UI and textured FlyWire *Drosophila* head mesh.
- [`tests/`](tests/) — Unit tests covering connectome wiring, exact `2304`-D / `378`-D / `700`-muscle symmetry, DAC policy sparse/dense parity, vision STE, and fall tracking.
- [`docs/`](docs/) — Detailed experimental logs, architecture notes, and biomechanics design docs.

## Verification & Docs

Run active Stage 4/5/6, arena, and symmetry unit tests (outside the read-only sandbox for FlyWire matrix files and scratch assets under `/home/mark/tmp/human-fly`):

```bash
.venv/bin/python -m unittest tests.test_axis_symmetry tests.test_terrain_arena tests.test_flywire_command_dac tests.test_flywire_dac_policy tests.test_flywire_distill_s4 tests.test_roll_fall_tracker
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
