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

## Latest Verified Milestone · Stage 9 v1

- **4-Expert Arena Teacher (`out_axis_loco_s9_fused/axis-best.pt`):** Added `StanceSupportTracker` (`+0.08/+0.16 m` stair support calibration), `-165 N head_neck` `frontal_jab` capture-stepping training/eval, recovery-gated gait penalties, and `0.21 m` step-over lift (`out_step_over_spec_s9`: `det_step_over_toe_z = 0.23 m`, `det_step_over_surv = 1.0`). 4-expert fusion achieved `det_axis_score = 28.4241`, `det_surv = 0.9375`, `det_push_surv = 0.9444`, `det_frontal_jab_surv = 0.9167`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.22 m`, `det_walk_st_asym = 0.007`, `det_walk_com_frac_l = 0.518`, `det_walk_arm_corr = 0.953`, and `det_jog_flight = 0.252`.
- **Binary-DAC Evaluation (`eval_dac_s5.json`, `350` ticks, `--arena-model --arena-curriculum --arena-prob 0.35 --no-recoverable-falls --no-mirror-augment`):** Added ring-buffer fall poisoning guards and zero-fall metrics (`det_zero_fall_surv`). `out_flywire_dac_s9_v2/dac-best.pt` reached `det_dac_score = 48.7357` (vs `silence_hubs_ablation: -0.4288`, `det_jog_vf` drops `1.362 -> 0.374`, `det_jog_flight` `0.262 -> 0.0`, `det_walk_arm_corr` `0.93 -> 0.174`), `det_zero_fall_surv = 0.7871`, `det_push_zf = 0.9722`, `det_frontal_jab_zf = 0.8056`, `det_turn_l_zf = 0.73`, `det_turn_r_zf = 0.892`, `det_crouch_surv = 0.889` (`pz = 0.756 m`), `det_step_over_surv = 0.833` (`toe_z = 0.203 m`), `det_walk_st_asym = 0.01`, `det_walk_com_frac_l = 0.509`, `det_walk_vl_abs = 0.01`, and `det_jog_flight = 0.262`.
- **Stage 9 Vision (`S -> L_pre -> U`), Corridor Debris & Zero-Fall Obstacle Courses (`out_flywire_vision_s9p2_v6a`):** Added `vis-06b-corridor-debris` (corridor pillars forcing full-width curb + 8 cm step traversal), `combo_step` (`step_over` + avoidable hazards) vision training, `loss_no_back`, `step_w`-damped lateral/yaw oracle stabilization, and finish-line `stop_goal` sensory transitions. Reached `phase2a_val_hub_mae = 0.0839` and completed **all `7/7` navigation/obstacle courses zero-fall** in standalone closed-loop eval (`vis-01` `4/4` wps, `vis-02` `20.0 s`, `vis-03` `1/1` wp, `vis-04` `30.0 s`, `vis-05` `3/3` wps, `vis-06` `20.0 s` zero landmines, `vis-06b` `20.0 s`). *Honest limitation:* `out_getup_spec_s9` reached `stage_lo = 0.55` with `det_getup_rate = 0.0`, so flat-floor falls (`vis-07`, `dac-03`, `dac-05`) still do not stand back up cleanly.
- **Interactive 3D Viewer ([`web/viewer/`](web/viewer/)):** Lazy-loaded Three.js Walking Lab replay suite (`16` episodes `dac-01..08` + `vis-01..06`, `vis-06b`, `vis-07`, `16,099` frames, `4.68 MB` initial HTML bundle + gzipped `episodes/*/run.json.gz`; **`13/16` zero-fall completions** vs Stage 8's `6/15`, including `dac-02`, `dac-08`, and all `7/7` `vis-01..06b` courses) with flanked corridor obstacles, speed pills, textured *Drosophila* head, fly-swatter impacts, and COM/foot-load telemetry. Local review server URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s9-v1-20261221/index.html` and `http://localhost:8765/flywire-s9-v1-review-20261221/index.html`.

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
