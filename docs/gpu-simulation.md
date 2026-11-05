# GPU physics feasibility and compatibility

Native MuJoCo remains the controller acceptance environment. The 2 November
experiments establish a bounded MuJoCo Warp prototype, not a faster RL trainer or
a newly robust fly controller. No native dependency, XML, retained checkpoint or
final-test split was replaced.

## Verified execution

Official hash-pinned `mujoco-warp==3.17.0` and `warp-lang==1.18.0` are installed in
`/home/mark/tmp/human-fly/mjwarp-20261102/packages`. Native MuJoCo stays at 3.17.0.
The body has 85 velocities, 700 muscles/tendons and 2,828 wrap elements. Both site
and sphere/cylinder wrapping execute. The native Newton/Euler configuration and
100-iteration limit are retained. Warp's converter automatically raises the
solver tolerance to 1e-6; this comparison explicitly restores native 1e-8 rounded
to float32. That setting may be slower than Warp's normal float32 default.

On this WSL host, Warp's unsuffixed `libcuda.so` lookup initially selected the
installed Linux driver and found no GPU. The worker now starts with the local
`LD_LIBRARY_PATH=/usr/lib/wsl/lib`, checks the authorized device UUID and verifies
the WSL shim/versioned-driver mappings. This changes only that worker's loader
path, not the system or working Torch environment. Initial failed attempts and
their logs remain preserved.

The exact native fixture replays 1,000 physics steps / two simulated seconds,
including a 100 N arm jab, from saved physical inputs. Its native states match
the recording bit-for-bit. GPU results use identical input sequences and cloned
starts:

| GPU worlds | Model/data arrays | Warm aggregate physics steps/s | Control intervals/s with transfers and checks |
| --- | --- | --- | --- |
| 1 | 15.51 MB | 527 | 48.4 |
| 4 | 17.27 MB | 2,008 | 184.9 |
| 16 | 24.33 MB | 7,321 | 683.3 |

Cold first-step compilation took 100.49 s. Whole-device peak was 748,683,264 bytes,
including existing desktop/driver overhead. No overflow, nonfinite state or clock
reset occurred. The native one-world replay measured 1,389 physics steps/s,
including recording/assertions; it is not a parallel CPU or end-to-end RL comparison.

First-step errors are small, but fixed-input GPU motion diverges substantially by
two seconds. Activation remains close while pose and velocity diverge. This is
why executing the model and measuring throughput cannot establish a useful walker.
Evidence: `artifacts/verification/mjwarp-gpu-v3-20261102/`.

## Live feedback

`human_fly.warp_bridge` copies eleven GPU cache fields into a read-only host
mirror for the released observation builder and anatomical force coordinates.
The mirror is never stepped or copied back into GPU poses. Frozen normalization,
CycleFrame(1), and native accumulated logical control/reference clocks are kept.
Actual float32 simulation clocks are recorded separately. CPU conversion verified
exact float32 field, raw/normalized-observation and action round-trips. Initial
action differences from native precision stayed below 1.2e-6. Complete native
reference targets/clocks matched recorded controls exactly.

Eight training-only comparisons use starts 650/651, teacher/retained fly, and
calm/100 N right-arm jab. Both controllers execute on CPU, with live GPU physics:

| Eight-second condition | Native no-fall cases | GPU no-fall cases |
| --- | --- | --- |
| Teacher, calm | 2/2 | 2/2 |
| Teacher, jab | 2/2 | 1/2 |
| Retained fly, calm | 2/2 | 2/2 |
| Retained fly, jab | 0/2 | 0/2 |

The teacher's GPU-only fall occurs at 5.44 s. Fly jab fall times are 3.32/3.52 s
natively and 3.28/5.24 s on GPU. All recorded falls include 1.5 s of aftermath.
There are no invalid/interrupted cases. Maximum GPU/logical clock difference is
0.215 ms over eight seconds. The one-world live-feedback scope took 2m00.21s,
peaked at 1,811,112 KiB host RSS and 748,683,264 bytes whole-device VRAM.
These small counts establish a working compatibility prototype, not a recovery
success rate or native transfer of a newly trained GPU policy. Current inference
and field copying are serial; this is not yet the batched performance path.

Evidence: `artifacts/verification/mjwarp-closedloop-20261102/`. The native controls
are preserved separately from GPU trajectories. Display conversions contain
recorded poses/velocities/activations only, explicitly not resumable native states.
The [comparison page](../artifacts/mjwarp-review-20261102/index.html) links eight
verified paired replays and both standalone plots. The fixed-input plot measures
about 0.53 m mean pelvis-position disagreement by two seconds; the live-feedback
plot shows close calm motion but materially different jab trajectories. No-fall
through eight seconds is a censored observation, not proof of sustained recovery.

Export retained 2,943 frames, including every selected fall's 1.5 s aftermath.
Its 23.5 MB viewer passed native/pose-only value and mesh checks, all browser
camera/force controls and explicit backend labels; unavailable GPU momentum/load
charts are disabled. The final tests/build/plots/export/browser scope took
29.82 s after AIRA admission, 2,172,256 KiB peak host RSS and zero project VRAM.

## Independent batches and daytime pacing, 2 November

Four and sixteen independently seeded worlds now pass batched live feedback and
isolated reset checks. Starts 660–675 are training-only; 676–679 are reserved
reset templates. All commands still use the retained, hash-pinned graph actor.
There is no optimizer in this diagnostic. The bridge keeps each world's reference
clock, disturbance RNG and episode bookkeeping separate.

| Measured daytime loop | Four worlds | Sixteen worlds |
| --- | --- | --- |
| Valid control intervals per world | 260 | 267 |
| Aggregate control intervals/s, including CPU inference, transfers and recording | 52.70 | 124.05 |
| Loop wall time | 19.73 s | 34.44 s |
| CUDA physics-step p95 / maximum | 2.204 / 3.314 ms | 2.450 / 2.721 ms |
| Whole-device VRAM peak | 778,043,392 bytes | 778,043,392 bytes |

The daytime path uses `--gpu-daytime`, 5 ms cooperative work targets and measured
10 ms pauses after `wp.synchronize_device('cuda:0')`. Each captured submission is
one 2 ms physics step. CPU Torch inference leaves no additional CUDA context to
drain; moving inference/optimization onto Torch CUDA would require verifying both
contexts. The sixteen-world minimum actual pause was 10.021 ms. Maximum host
block time was 21.97 ms, including scheduling, while the CUDA-event maximum above
measures physics execution. Setup/cold compilation is reported separately.
These measurements do not guarantee desktop latency or predict learning speed.

Reset tests cover normal, fallen and deliberately invalid worlds. All 150 active
per-world arrays and unaffected contact entries are exact immediately afterward.
Unaffected next-step differences are within measured float32 repeat variation
and the declared tolerances; sixteen-world maximum qvel error is 1.05e-5 versus
1.62e-5 between identical repeated calculations. New worlds also agree with
independently constructed fresh starts. The wrapper preserves the shared contact
count and marks reset-world holes invalid until collision rebuild; consumers
must not interpret those holes as world-zero contacts.

Actual GPU contact forces are saved in both local and world frames every control
interval. Independent decoding of the copied GPU constraints agrees within
2.29e-5. Full final GPU arrays are saved for later audits without repeated physics.
Four-world calm/back-shove starts finish 5.20 s; both lateral jabs fall. In sixteen
worlds all four calm starts finish 5.34 s, seven pushed worlds fall within the
nominal four-second horizon and three fall during the tail. Those three have
right-censored aftermath. This is short diagnostic evidence, not a recovery gate.

Evidence: `artifacts/verification/warp-batch-{four,sixteen}-20261102/` and
[daytime specification](../ops/mjwarp-daytime-20261102.md). Follow the latest
[progress](progress.md) for the subsequent offline measurement and replay checks.

The corrected offline mechanics audit now covers 4,288 recorded sixteen-world
frames and twenty independent final-state reconstructions. A compatibility bug
was caught: the canonical `contact.geom` IDs must be used because the copied
GPU data does not populate deprecated `geom1/geom2` fields. The old final-state
contact/impulse audit is explicitly superseded. Corrected force totals agree
with independent constraint decoding within 9.16e-5 N; current-pose COM, velocity
and angular momentum agree exactly. The full trace's impulse residual p95 is
0.00612 N·s and maximum 0.6615 N·s; it remains a diagnostic, not a reward.
See [audit](../artifacts/biomechanics/warp-batch-v3-20261102/report.json),
[review](../artifacts/warp-batch-review-20261102/index.html) and
[eight verified replays](../artifacts/three-viewer-warp-batch-20261102/index.html).
Selected falls have complete aftermath and the sixteen-world runs show measured
GPU load and momentum charts. No optimizer ran in this daytime continuation.

## Remaining work before broader learning

1. Turn the verified batch/reset interfaces into an episodic training collector.
   Verify per-world fall versus horizon termination, bootstrapping and reward
   observations, repeated resets and checkpoint/resume handling. A single reset
   audit is not yet a verified vectorized RL environment.
2. Finish qualifying current-state mechanics and actual GPU forces for the
   collector. Preserve the existing 2 ms cache-timing distinction; a native host
   solve at a GPU pose cannot substitute for measured GPU ground-reaction forces.
   Discrete impulse residuals remain diagnostics, not reward targets.
3. Specify one stability-preserving learning endpoint with broader independent
   training starts and push timing/duration/direction coverage. Keep native calm
   and recovery development gates authoritative; no intermediate selection or
   final-test leakage. Do not merely repeat the rejected small fits.

All experiments use the existing AIRA/time/aggregate-VRAM supervisor, small
explicit capacities and a 3 GB exploratory bound. The verified daytime path above
uses the 10 GB aggregate cap and 9 GB whole-device watchdog. Overnight `--gpu`
remains unpaced within its 8 GB budget and scheduled cutoff. No other GPUs or
paid compute are used.

Sources: [official MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)
and [official implementation](https://github.com/google-deepmind/mujoco_warp).
Their compatibility/performance statements motivate the experiments; the numbers
above are this repository's actual local measurements.
