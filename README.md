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

## Latest Verified Milestone · Stage 14 v1

- **Singularity-Free SO(3) Yaw Invariance, Ascending Postural Shunt (`P -| H`), 7-Environment Confined Get-Up, Real `"300"` Bottomless Well Pits, Sinuous Sarlaccs & `[P4]` Kitchen-Sink Gauntlet ([`human_fly/axis_symmetry.py`](human_fly/axis_symmetry.py), [`human_fly/flywire_dac_policy.py`](human_fly/flywire_dac_policy.py), [`human_fly/terrain_arena.py`](human_fly/terrain_arena.py), [`human_fly/arena_rollout.py`](human_fly/arena_rollout.py), [`human_fly/flywire_dac_vision.py`](human_fly/flywire_dac_vision.py), [`web/viewer/viewer.js`](web/viewer/viewer.js)):** Fixed all 10 P0 audit findings across physics, symmetry, policy, vision, and viewer: replaced the `±90°/180°` pitch-roll yaw singularity with singularity-free `SO(3)` `pelvis_heading_cs`; implemented real MuJoCo bottomless pits via `floor` `contype/conaffinity = 0` without mutating `geom_pos` (preserving upper-body+foot collision bits across sequential runs); fixed `get_leg_actuator_indices` (`50/50` leg actuators per side) and `_extra_sensory_live(update_state=False)` double-call shear corruption; added ascending postural shunt `P -| H` (`postural_shunt=True`), 2-layer `vision_hidden=256` + analytic bit-variance glitch suppression (`val_hub_mae` nearly halved `0.0787 -> 0.0436`!), 7-environment confined/uneven `0.0 N` get-up (`flat`, `stairs`, `rocks`, `slope`, `tight corridor walls`, `overhead low bar`, `loose scree`), `AsymGatedMirroredActor` *ukemi* roll-to-stand, quiet standing triad, physical double-bar gate on `[D4]`, and the new **`[P4]` Ultimate Kitchen-Sink Gauntlet** combining `"300"` well pit, 90° wall-mined corner, low duck bar, stairs, unavoidable floor mines + roller, swatter strike, and sinuous Sarlacc pit.
- **Stage 14 Pure Winner (`out_flywire_dac_s14_v2` -> `s14_winner/vision-s5p2-best.pt`, SHA-256 `43d1807a63a3...`, zero Stage 13 blending):** `out_flywire_dac_s14_v2` achieves `det_dac_score = 57.28` (`v2b` `61.43`), **`det_getup_rate = 81.0%`** (`92.9%` supine, `92.9%` side, `57.1%` prone, mean `2.69 s`), **`det_stand_quiet_frac = 32.2%`**, **`det_roll_clear = 14.3%`** (`det_roll_min_up = -0.672`), and `100%` survival across crouch/strafe/turn/push/step-over/roll. Paired with the sharp `vision_hidden=256` STE vision head (`val_hub_mae = 0.0436`), local bit-exact evaluation across all **18** autonomous vision courses (`[A1]–[P4]`) achieves **`11/18` pass, `11/18` full course finishes, `+137.4` total course score, `42` waypoints, and `+237.5 m`** (up from Stage 13's `9/17`, `7` finishes, `+46.2` score — **while running on harder real-pit / 250 N closest-foot Sarlacc / 9-body wall-mine physics!**): clean zero-fall finishes on `[A1]–[A3]`, `[B2]`, `[C1]` rough rocks (`0` mines!), **`[P1]` real `"300"` bottomless pits (`20.12 s`, `4/4` wps, `+27.9`)**, **`[P2]` 250 N sinuous Sarlacc (`17.64 s`, `3/3` wps, `+30.0`)**, and **`[P3]` wall-mine maze (`15.56 s`, `4/4` wps, `0` mines, `+28.4`)**; recovery finishes on `[B4]` (`1/1`), `[C3]` knockdown (`1/1`), and `[G1]` full obstacle course (`2/2`); plus **`[P4]` Ultimate Kitchen-Sink Gauntlet (`48.90 s`, `4/5` wps, `2/3` recoveries before a late Sarlacc grab)**. Causal `silence_hubs=True` ablation collapses finishes to `0/18` (`0` waypoints). *Honest remaining limitations:* `[B1]` stairs (`+7.94 m`), `[B3]` corridor debris (`+6.34 m`), `[C2]` loose scree (`+9.44 m`), `[C4]`/`[D4]` continuous dive-roll-to-stand (`+5.40 m` / `+7.21 m` past the physical double-bars without yet rolling smoothly back to standing), and `[G2]`/`[G3]` long gauntlets (`+11.6 m` / `+14.1 m`).
- **22-Episode 3D Viewer with Slightly-Behind Course-Visible Camera, `"300"` Wells, Sinuous Sarlaccs & 25% Payload Slimming ([`web/viewer/`](web/viewer/)):** `Close Chase` now starts slightly behind and angled off-center looking ahead down the course along smoothed heading (with wall cutaway fade, wheel + left/right-drag chase→orbit handoff, and orbit offset persistence across episode switches); renders `"300"` circular carved-stone well shafts with open abyssal depth and 6 multi-segmented `'ZYX'` sinuous Sarlacc tentacles + curved animated grab tentacle + scrub timeline event markers; fixes `Ctrl+/-` browser zoom hijack and `<button>` focus trap; slices body payloads to `81` human bodies (`100 MB -> 75 MB` even with 22 episodes). Verified live in headless Chromium + SwiftShader (`22/22` episodes, `24,809` frames, `0` page/console errors, HTTP `200 OK`) and `47/47` `test-core` unit tests OK. Local review URLs (when serving `artifacts/` on port `8765`): `http://localhost:8765/three-viewer-flywire-s14-v1-20270102/index.html` and `http://localhost:8765/flywire-s14-v1-review-20270102/index.html`.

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
