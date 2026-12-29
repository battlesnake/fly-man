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

## Latest Verified Milestone · Stage 10 v1

- **Strict `0.0 N` Flat-Floor Get-Up Breakthrough & Peripheral Capacity (`human_fly/flywire_dac_policy.py`, `scripts/train_flywire_dac_s5.py`):** Added backward-compatible LayerNorm+SiLU peripheral encoders/decoders (`prop_hidden=768`, `decoder_hidden=1024`, `decoder_layers=2`) without modifying a single real FlyWire v783 synapse (`U -> H -> L_post -> M`, `P -> L_prop -> M`, `S -> L_pre -> U`), eliminating the `prop_encoder` `tanh` saturation wall and dropping distillation `bc_rmse` from `0.308 -> 0.1977`. Combined with hysteresis get-up routing and command-invariant floor recovery, `out_flywire_dac_s10_v4b/dac-best.pt` reached **`det_dac_score = 67.689`** (up from Stage 9's `48.74`), `det_surv = 0.9844`, and **`det_getup_rate = 90.5%`** at strict **`0.0 N`** assist (`supine 96.4%`, `prone 85.7%`, `side 89.3%`, mean `2.96 s`) alongside `det_jog_vf = 1.787 m/s`, `det_jog_flight = 0.264`, `det_strafe_l/r = +0.546 / -0.591 m/s` (`100%` surv), `det_step_over_toe_z = 0.314 m` (`100%` surv), and `det_walk_arm_corr = 0.846`. Causal `silence_hubs=True` ablation collapses `det_jog_vf` `1.787 -> 0.161`, `det_strafe_l/r` `-> +0.039/+0.032`, `det_roll_clear` `0.107 -> 0.0`, and `det_walk_arm_corr` `0.846 -> 0.060`.
- **Solid Obstacles, Steeper Stairs, Rock Fields & Corridor Double-Bar Dive/Roll (`human_fly/terrain_arena.py`, `human_fly/flywire_dac_vision.py`, `s10_winner/vision-s5p2-best.pt` `w25_25_50_v4e`, SHA-256 `9a119742e94e...`):** Upgraded arena obstacles to physically solid colliders (zero clipping in `vis-04`/`vis-06b`), added steeper stairs (`0.08..0.38..0.08 m`) + corridor debris (`vis-05`), two rock-field courses (`vis-08` fixed rough rock field and `vis-09` dynamic loose-rock scree with lowered CoM `hc = -0.095 m`), and solid corridor upper+lower double-bar dive/roll (`vis-10`, `[0.32 m, 1.25 m]` aperture). In native local CPU closed-loop autonomous vision (`val_hub_mae = 0.0870`), **`9/11` vision scenarios pass completely** (`vis-01` `4/4` wps, `vis-02` `20.0 s`, `vis-03` `1/1` wp, `vis-04` `30.0 s` `1/1` recovered, `vis-05` `28.0 s` `+16.50 m` `1/1` recovered, `vis-06` `20.0 s` `2/2` recovered, **`vis-07` strict `0.0 N` knockdown get-up `25.0 s` `1/1` recovered in `2.88 s`, `2/2` wps, `+15.07 m`**, **`vis-09` loose rock scree `25.0 s` `0` falls**, and **`vis-10` corridor double-bar dive/roll `25.0 s` `0` falls, `bar_clear_pass=True`, `min_up=-0.555`, `head_z=1.036 m`, stood back up to `0.867 m`, `2/2` wps, `+14.70 m`**); causal `silence_hubs=True` collapses every scenario (`0/2` wps across all courses, `vis-10 bar_clear_pass=False`). *Honest limitations:* `vis-08` traversed `+12.71 m` (`23.48/25.00 s`) before a late stumble `1.5 s` before horizon, and `vis-06b` tripped on corridor debris at `10.64 s` (`+6.16 m`) without standing back up within `6.5 s`.
- **Interactive 3D Viewer ([`web/viewer/`](web/viewer/)):** Lazy-loaded Three.js Walking Lab replay suite (`20` episodes `dac-01..09` + `vis-01..10`, `21,852` frames, `4.72 MB` initial HTML bundle + streamed gzipped `episodes/*/run.json.gz`; **`18/20` full-horizon survivals/recoveries**, including **`9/9` scripted DAC runs** with `dac-03` `0` falls, `dac-05` `1/1` recovered, and `dac-09` dive-roll `0` falls) with 3D fixed/loose rock meshes, full-height double-bar barriers, speed pills, textured *Drosophila* head, and non-clipping fly-swatter impacts. Verified in headless Chrome + SwiftShader (`20/20` episodes, `0` page/console errors). Local review server URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s10-v1-20261229/index.html` and `http://localhost:8765/flywire-s10-v1-review-20261229/index.html`.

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
