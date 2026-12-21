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

## Latest Verified Milestone · Stage 8 v1

- **4-Expert Arena Teacher (`out_axis_loco_s8_fused/axis-best.pt`):** Added dedicated `--step-over-specialist` (`out_step_over_spec_s8b`: `det_step_over_toe_z = 0.302 m`, `det_step_over_surv = 1.0`), turn slip/yaw-overshoot alignment (`turn_left vl = -0.099`, `turn_right vl = 0.089`), signed lateral foot separation, and `crouch -> rise` braking. 4-expert fusion achieved `det_axis_score = 31.0578`, `det_surv = 0.9375`, `det_push_surv = 0.9744`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.299 m`, `det_walk_st_asym = 0.006`, `det_walk_com_frac_l = 0.507`, `det_walk_heel_min = 0.603`, `det_walk_arm_corr = 0.938`, and `det_jog_flight = 0.406`.
- **Binary-DAC Evaluation (`eval_dac_s5.json`, `--arena-model --arena-curriculum --arena-prob 0.35 --recoverable-falls --no-mirror-augment`):** `det_dac_score = 26.2677` (`silence_hubs_ablation`: `16.5207`, `det_jog_vf` drops `1.419 -> 0.517`, `det_jog_flight` `0.37 -> 0.068`, `det_step_over_toe_z` `0.283 -> 0.166`), `det_surv = 1.0`, `det_push_surv = 1.0`, `det_slow_walk_surv = 1.0`, `det_turn_l_surv = 1.0`, `det_turn_r_surv = 1.0`, `det_crouch_surv = 1.0`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.283 m`, `det_walk_arm_corr = 0.807`, `det_jog_flight = 0.37`, `det_jog_sh_pitch_min = 62.9°`, `det_fall_penalty = 0.732`.
- **Stage 8 Vision (`S -> L_pre -> U`), Edge-Aware Step-Over & Backward-Chained Get-Up Finding:** Autonomous vision reached `val_hub_mae = 0.0781`, eliminated the low-bar rise lunge fall (`vis-02-low-bar-duck`: `20.00 s` zero-fall on GPU, `under_bar_max_head_z = 1.325 m`), completed `vis-03-obstacle-sidestep-hit` (`20.00 s`, `disp_loc_x = 14.85 m`), extended flanked `vis-04-full-obstacle-course` (`30 s` horizon, centered step) to `27.88 s` (`fell_at = 21.88 s`, `2/3` wps), and pushed `vis-06-debris-gauntlet` from `4.20 s` (`+4.42 m`) to `20.00 s` (`fell_at = 17.82 s`, `2/3` wps, `+12.56 m`). *Honest limitations:* zero-assist backward-chained get-up (`out_getup_spec_s8b`) progressed `stage_lo` cleanly from `0.65 -> 0.15` (`0.0 N` assist) with intact upright scores via exact trunk affine rescaling, but reached `det_getup_rate = 0.0` so flat-floor falls (`vis-05..07`, `dac-08`) still do not recover to standing; continuous slalom turning (`dac-02`) and stairs (`vis-05`) also still fell early in viewer playback.
- **Interactive 3D Viewer ([`web/viewer/`](web/viewer/)):** Lazy-loaded Three.js Walking Lab replay suite (`15` episodes `dac-01..08` + `vis-01..07`, `13,610` frames, `4.68 MB` initial HTML bundle + gzipped `episodes/*/run.json.gz`; `6/15` zero-fall `20.00 s` runs `dac-01, 03, 04, 06, 07` + `vis-03`, plus `vis-02` `20.00 s` borderline recovery) with flanked step-over obstacles, speed pills, textured *Drosophila* head, fly-swatter impacts, and COM/foot-load telemetry. Local review server URL (when serving `artifacts/` on port `8765`): `http://localhost:8765/flywire-s8-v1-review-20261221/index.html`.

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
