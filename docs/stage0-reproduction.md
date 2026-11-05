# Reproducing the human locomotion teacher

Implemented on **2026-10-29**. This establishes the human-body baseline. There is
no fly policy, room navigation, or visual observation in these episodes.

## Environment and assets

- msgym: `ad3aac166dab3577d7d16b4a03faccef94c7aac7`.
- MS-Human-700 submodule: `2d686957aefd5739cf4d2859a6acfd94c8f84400`.
- Released `LocomotionLegs.zip`, SHA-256
  `8f442634f9e90cf8cd38de22f74fc0da0b9d842b726cbaf812161533e82313f4`.
- 100 muscle actions, 748 observations, 2 ms physics steps, and 20 ms control
  steps. The observation contains body state and current/future motion references.
- Python 3.12.3, PyTorch 2.10.0+cpu, Stable-Baselines3 2.7.1, Gymnasium 1.2.3,
  NumPy 2.4.2, MuJoCo 3.17.0. Exact dependencies are in
  [requirements-stage0.lock](../requirements-stage0.lock).

The saved checkpoint records Python 3.12.12 and CUDA PyTorch 2.10.0; our patch-level
Python and CPU backend differ. It does not record its original MuJoCo version.
This is a measured reproduction on the versions above, not proof of bit-identical
results on the original training machine.

We use the pinned upstream `SAC_DynSyn`, saved `VecNormalize` statistics with
updates disabled, and upstream `MuscleNormWrapper`. Its mapping is
`sigmoid(5 * (action - 0.5))`; a normalized action of zero is not zero activation.
The passive baseline bypasses this wrapper and applies actual zero muscle control.

Sources: [environment repository](https://github.com/LNSGroup/msgym),
[released checkpoints](https://github.com/LNSGroup/msgym/releases/tag/Checkpoints),
[body repository](https://github.com/LNSGroup/MS-Human-700).

## Commands

Run only in the authorized overnight window. The scratch root is
`/home/mark/tmp/human-fly`. The supervisor refuses new work from 08:15 and bounds
jobs to finish before 08:25. AIRA provides the outer cgroup and timeout.

```sh
aira confine --name human-fly-assets --owner human-fly --memory-max 1G --timeout 300s -- python -m human_fly.runtime --seconds 270 -- python scripts/fetch_stage0_assets.py
aira confine --name human-fly-install --owner human-fly --memory-max 3G --timeout 900s -- python -m human_fly.runtime --seconds 840 -- python scripts/install_stage0.py
aira confine --name human-fly-eval --owner human-fly --memory-max 3G --timeout 360s -- python -m human_fly.runtime --seconds 330 -- .venv/bin/python -m human_fly.stage0 --mode teacher --seeds 0 1 2 --output artifacts/stage0/new-teacher-run
```

Use a fresh output directory for each evaluation. `--render-stride 0` disables
rendering; `--mode zero` tests passive muscles; `--mode reference` uses the
upstream gravity-off kinematic playback. `--stochastic` matches the sampling mode
in the upstream evaluation script. The default deterministic mode is useful for
paired comparisons.

Generate the review page after recording:

```sh
python -m human_fly.review
```

Open [the local review](../artifacts/review/index.html). It contains six videos,
including the observed failure and reference/passive comparisons. Select videos
and use the shared play/pause/speed controls. The tracking plot and telemetry
follow displayed frame time. The page works directly from disk and requires no
running server. Generated artifacts are ignored by git and remain local.

## First measured results

| Evaluation | Completed 3.52 s horizon | Other result |
| --- | --- | --- |
| Deterministic teacher, seeds 0–9 | 9/10 | Seed 5 tracking failure at 0.26 s |
| Stochastic teacher, seeds 0–9 | 8/10 | Seed 2 at 3.04 s and seed 5 at 0.20 s |
| Passive muscles, seed 0 | 0/1 | Tracking failure at 0.10 s |
| Kinematic reference, seed 0 | 1/1 | Pose playback; not learned physical control |

These small samples are diagnostic, not population success estimates. The failure
condition is the upstream joint-tracking threshold; it is not a measured fall.
Reference reward should not be compared as evidence of physical controller quality.

For the ten deterministic episodes, 1,597 control steps took **2.78 s** of rollout
loop time: **575 steps/s including policy inference and state capture**, or
**916 steps/s for environment stepping alone**. These figures exclude model load
and final trace compression/writes. No RL training throughput has been measured.

Three teacher videos at 640×480 and 25 FPS required **24–48 s** each to capture
3.52 s of simulation. OSMesa rendering dominated. AIRA observed peak RAM of about
**1.92 GB** for that recording job. CPU PyTorch and software rendering allocated
no CUDA model memory; no GPU experiment has been run.

## Validation and current limits

- 31 artifact checks passed: timestamp spacing, observation/action lengths,
  sigmoid-to-muscle mapping, applied controls, gravity, and encoded frame counts.
- For seeds 0, 1, 2, and the failure seed 5, rendered and headless runs have
  **bit-identical observations, actions, rewards, and recorded simulator states**
  on this implementation. Audience capture did not perturb the controller.
- Episodes preserve raw and normalized body observations, actions, reference
  targets, integration states, rewards, and video timestamps in `traces.npz`.
- Contact counts are captured once per control step. Substep contact/impulse
  recording is still needed before swatter impacts.
- Integration-state snapshots support a future recorded-state viewer. They do
  not alone implement policy/task continuation or an interactive live demo.
- Initial runs record source hashes; subsequent runs also retain source and
  dependency snapshots. Runtime logs and validation details are in `artifacts/`.

The baseline is useful for teacher-guided experiments, but its random-phase reset
failure should remain in the regression suite. Do not attribute that failure to
the fly network when comparing a student.

## Student and replay extension

A learned checkpoint can now be evaluated with the same physical environment:

```sh
aira confine --name human-fly-student-eval --owner human-fly --memory-max 2G --timeout 300s -- \
  python -B -m human_fly.runtime --seconds 270 -- \
  .venv/bin/python -m human_fly.stage0 --mode student \
  --checkpoint artifacts/imitation/graph-longer/checkpoint-007000.pt \
  --graph-backend compiled --torch-threads 2 --seeds 100 101 102 \
  --render-stride 0 --output artifacts/stage0/example-student-evaluation
```

Use a fresh output directory. `--silence-readout` is an explicit ablation, recorded
in metadata. Student evaluation contains no teacher assistance.

Recorded episodes can be rendered from side, front, oblique, or top cameras using
`python -m human_fly.replay --episode PATH --camera oblique --output NEW_PATH`
inside the same bounded AIRA/runtime wrapper. The source episode hashes, exact
frame timestamps, restoration error, and render costs are recorded. This is state
playback, not resumed simulation. `python -m scripts.render_selections --run PATH`
selects best, nearest-median, and worst returns, preserving the full summary.

The review discovers derivatives under `artifacts/replays/`; regenerate it with
`python -m human_fly.review`. Evaluation and replay tools should be invoked as
modules from the repository root so their imports resolve consistently.
