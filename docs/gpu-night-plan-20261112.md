# GPU night plan: 12 November 2026, 01:00–08:00 Europe/Tallinn

Goal: start a general motion tracker, a privileged teacher that can perform
walking at other speeds, side-steps and stance changes from retargeted mocap,
trained with batched MuJoCo Warp physics on the RTX 5080. It is the route to
recovery footwork the current one-gait teacher cannot produce (results
§12–13). The fly-graph student later learns from it by DAgger, as before. All
engineering and testing happens on CPU during the day; the night runs whichever
tier is ready, so the GPU is never idle.

## Tiers (decided at 20:00 on 11 November from daytime test results)

| Tier | Night job | Needs | Value |
| --- | --- | --- | --- |
| T1 | **Tracker PPO** in Warp, from the msgym teacher (preferred) or a BC tracker | P1–P4, P6–P8 (+P5 only if the teacher cannot be ported) | the long-term route: new footwork |
| T2 | **GPU PPO of `graph-bal2x`**, adaptive curriculum, head weight 0, 20–30 M steps | P1, P2, P6, P8 | answers whether CPU sample rate was what blocked PPO (§13: 13.8 M CPU steps gave nothing) |
| T3 | GPU behaviour cloning on the known-good `human_fly.runtime --gpu --gpu-telemetry inproc` path | nothing new | keeps the window useful if Warp cannot run |

Cut-off: if the P6 smoke run (Warp on CPU) is not green by 20:00, T2 cannot run
either and the night uses T3. If P6 is green but the tracker pieces are not, T2.

## Night timeline

| Time | Stage | Pass condition | If it fails |
| --- | --- | --- | --- |
| ~00:40 | Admission to the aira slice, then wait inside the scope; CPU pre-flight (tests green, inputs present, GPU idle) | all checks | no GPU launch; report |
| 01:00–01:25 | **Gate A, throughput and telemetry**, with `graph-bal2x` through the existing `physical_batch` (no tracker needed): 256 / 512 / 1,024 worlds, 6 min each | the device-wide VRAM monitor reports throughout with no gap > 3 s; VRAM < 7 GB; invalid physics < 0.1% of decisions | largest passing world count; none passes → T3 |
| 01:25–01:55 | **Gate B, GPU vs native physics**: `graph-bal2x` (and the teacher, if ported to batched observations) on 30 training-mirror disturbance cases + 10 calm | survivors within 3 of native per condition | the main run continues; its checkpoints are judged by native evaluation in any case |
| 02:00–07:30 | **Main run** (T1 or T2), world count from Gate A; checkpoint every 15 min; native CPU evaluation of each checkpoint in parallel with capped workers | — | divergence (calm walking lost, NaNs): restart once from the last good checkpoint at half the learning rate |
| 07:30–07:45 | Wind down: final checkpoint, release the device, verify it is idle | GPU idle by 07:45 | |
| 07:45 | Report: Gates, throughput, native results per checkpoint | | |

Orchestrator safety: before every GPU stage it checks local Tallinn time and
refuses to start outside 01:00–07:45; the hard deadline is enforced by the
supervisor and by `aira --timeout`, computed from the actual launch time, so it
does not depend on this session staying alive.

Budget: measured batched rates with host-side observations were 458–1,809
decisions/s (random-stub 2,000–9,000). Plan on 10–30 M decisions for the main
run; more is upside.

## Tracker design (T1)

- **Preferred start: `graph-bal2x` with zero-initialised reference inputs.**
  Append reference-feature columns to the fly-graph student's input with zero
  weights: at step 0 it is exactly the robust balance-trained walker (no new
  behaviour cloning), and PPO learns to use the reference to follow clips. The
  tracker is then the fly graph itself, the project's end goal. Reference
  features (pelvis-relative key-body positions and root velocity/heading
  targets at +1, +2, +5, +10 ticks, pelvis heading frame) come from the P3 clip
  bank on the device.
- **Alternative: the msgym walking teacher, if it can be ported.** It is a SAC
  agent (twin Q critics, no value network: PPO would use its squashed-Gaussian
  actor with a fresh critic warmed up first). Port cost: a second, 85-coordinate
  kinematics model per world, finite-difference root acceleration and muscle
  force readings. It already
  tracks a reference (current pose, reference pose and 5 future reference poses,
  no phase input), and the retargeted clips are already in its 85-coordinate
  scalar chart. Porting needs a batched torch version of its observation
  (scalar-chart conversion: ZXY Euler angles, 6×6 root Jacobian solve,
  CycleFrame) with exact parity to native `adapter.observe`, and its value
  network for PPO. Its native clip results (falls after 0.7–1.5 s, §12) are the
  baseline. Last resort: a new MLP tracker initialised by behaviour cloning
  from teacher walks (P5).
- **Clips (training split only, `configs/mocap-curriculum-v1.json`)**: teacher
  walking cycle, ACCAD walk (1.53 m/s), side_left, side_right, stance;
  stretch: basketball, dance_steps, jab_left/right. Held out for development:
  quick_side, walking_other_subject, dance_other, tai_chi. Speed
  Uniform(0.9, 1.1).
- **Episodes**: reference-state initialisation at a random frame; after a clip
  ends, continue into the teacher walking cycle so transitions are learnt; small
  random pushes (difficulty 0.3).
- **Reward**: DeepMimic-style exp(−k·error) terms on pelvis-relative key-body
  positions, joint angles and root velocity/heading, a small alive bonus and
  control cost. Absolute root position is not tracked (the retargets need
  ~250–550 N of missing root force, so the tracker must adapt them). Early
  termination on a fall or mean key-body error > 0.4 m.
- **Success measure**: native CPU physics only — per clip, completion without a
  fall and pelvis-relative marker RMS; development clips separately; the walking
  cycle must stay at 100%.

## Daytime CPU preparation (11 November)

| # | Work | Acceptance | Tiers |
| --- | --- | --- | --- |
| P1 | Audit the Warp backend, collector, resets, observations; run their CPU tests. Monitor: `--gpu-telemetry inproc` reads the job's own `cudaMemGetInfo` heartbeat thread (`human_fly/vram_heartbeat.py`), which is device-wide and so includes Warp's allocations; the supervisor-side NVML queries that stalled on 8 Nov are not used. Open risk: the heartbeat thread stalling during long Warp kernels (20 s staleness fails closed) — Gate A tests exactly this | tests pass; heartbeat exercised under Warp in Gate A | all Warp tiers |
| P2 | Disturbance schedules in the batched backend (per-world force on a named body) | matches native force application on a fixture | T1, T2 |
| P3 | Clip bank: per frame free-root qpos/qvel (native transfer), key-body positions, joint angles, root velocity, per clip and speed | round-trip check against native kinematics | T1 |
| P4 | Reference features and imitation reward in torch, shared by the Warp collector and a native wrapper; `graph-bal2x` input extended with zero-initialised reference columns (teacher port only if this fails) | parity with native on saved states (Warp-on-CPU); extended student's actions identical to `graph-bal2x` | T1 |
| P5 | Only if P4's port fails: native teacher walks with DART noise → BC tracker | walks 30 s natively, calm, 10/10 starts | T1 |
| P6 | Batched PPO driver: GAE, clipped objective, KL guard, checkpoint and resume, hard deadline, reward on device | 8-world Warp-on-CPU smoke run: 20 iterations, exact resume | T1, T2 |
| P7 | Native evaluator for checkpoints (tracker: per-clip completion and marker RMS; student: training mirrors) | runs on the starting policy | T1, T2 |
| P8 | Night orchestrator with the safety rules above | dry run with stub stages on CPU | all |

Constraints carried over: GPU only 01:00–08:00 (device released by 07:45),
≤ 8 GB VRAM across all project processes (aim < 7 GB), every job under `aira
confine`, training sources 10–39 only, development cases only for evaluation,
no final tests.

## Decision and daytime results (11 November, 12:30)

**Tier: T1 (tracker PPO).** Every stage of the CPU dry run of
`scripts/night_orchestrator.py --dry-run --tier T1` (Warp CPU device, 4/8
worlds) completed in sequence: Gate A passed at both world counts (8 and 30
decisions/s on CPU), Gate B ran, the main tracker run wrote
`tracker-00008/00014.pt`, and the evaluator thread evaluated each checkpoint
natively on the training and development banks. The T3 path was exercised up
to its launch: it OOM-killed at the 4 GB dry-run cap. BC on four DAgger sets
has peaked at 16–19 GB before, so T3 now reserves 20 GB; it was not
re-run.

Gate B on one pair in the dry run is not comparable with the 10-pair native
baseline (calm 10/10, wind 6/10, lateral 5/10, back 5/10); the night run uses 10
pairs. Earlier single-case Warp/native comparisons flip in both directions
(chaotic divergence), which is why Gate B compares counts with ±3 tolerance.

Zero-tracker baseline (graph-bal2x with zero reference weights; native; starts
at 0, 1/3, 2/3 of each clip; "completed" = reached the clip end without a fall
or mean marker error > 0.4 m):

| Bank | Clips completed | Mean completed fraction | Mean marker error |
| --- | --- | --- | --- |
| training (8 mocap clips × 3 starts + teacher walk) | stance 1/3, basketball 1/3, jab_right 1/3, teacher_walk 1/1, others 0/3 | walk 0.43, side_left 0.81, side_right 0.62, stance 0.64, basketball 0.53, dance_steps 0.45, jab_left 0.51, jab_right 0.70 | 0.22 m |
| development (4 clips × 3 starts + teacher walk) | quick_side 1/3, teacher_walk 1/1, others 0/3 | quick_side 0.83, walking_other_subject 0.54, dance_other 0.48, tai_chi 0.37 | 0.20 m |

No start falls: the balance walker stays up but walks its own gait, drifting
off the reference until the 0.4 m loss limit. The night's success measure is
completion and marker error rising above these numbers with teacher_walk held
at 100%.

Orchestrator changes from the dry run (and an advisor review of the CUDA path):
- **Deadlines fixed before aira admission.** Every budget used to start after
  admission, so a queued main run could hold the GPU past 07:30 (the runtime's
  own window accepts until 08:15). Trainers now take `--deadline` (unix time):
  the main run and T3 get launch time + budget; gate stages get only the window
  end (07:40), so an admission wait (~6 min seen today) cannot cut a gate short
  and push the night to T3.
- **Uncounted CUDA warm-up** (smallest world count, 2 iterations) before Gate A,
  so first-time Warp kernel compilation does not fall inside a gate's budget.
- **VRAM telemetry fails closed:** a gate with a missing or zero
  `device_used_gb` fails (a device-wide `cudaMemGetInfo` reading is never 0).
- **Hold file:** `<night folder>/HOLD` refuses every later GPU stage; a running
  stage is stopped with `aira confine --kill hf-night-<stage>`.
- **Restart once** on failure, resuming `ppo.pt` at half the learning rate and
  the next smaller passing world count. `--lr` now overrides the saved optimiser
  rate on resume.
- **T1 VRAM headroom**: the tracker carries ~0.3–0.5 GB more than the Gate A
  probe (384 reset templates, clip bank), so T1 uses only world counts that
  measured < 6.3 GB. If none qualify but some passed 7 GB, the night runs T2.
- **Learning rates.** At the earlier 1e-5, each Adam step overshot the 0.02
  KL target 10–300× (KL 6–12 on the first update, then 0.15–0.9). With
  exploration σ = 0.05 in pre-tanh space over 138 groups, a small action shift
  is many σ, so the KL stop allowed one oversized step per iteration. On CPU (8
  worlds, 24 iterations), a base rate of 1e-6 with the zero-initialised
  reference layer at 30× (3e-5) gave KL 0.005–0.027 after the first update and
  the fastest reference-weight growth (1.6e-4 mean |w|, against 1.1e-4 at
  2e-6/10× and 2.8e-5 at 1e-5/1×). Night: base 1e-6, reference ×30 for T1, base
  1e-6 for T2 too (same network and σ; T2's KL at this rate is untested).
- Host-memory reservations from evidence. Earlier GPU Warp jobs peaked at
  1.4–2.6 GB and CPU-device dry runs at 2.0–2.6 GB, so gates get 5 GB and the
  main run 6 GB. Native tracker evaluation peaked at 1.6 GB (2,560 MB
  reserved); T3 gets 20 GB.
- The new modules ran under the CUDA interpreter (torch 2.10+cu128) with no
  GPU visible, on the CPU device: gpu_ppo, gpu_tracker, warp_eval.

Deviation from the tracker design above: episodes end at the clip's end
(truncated, value-bootstrapped) rather than continuing into the walking
cycle; teacher_walk is about a third of the reset frames, so walking is
still trained. Clip-to-walk transitions are a later change.

Launch (from the evening; the orchestrator itself waits for 01:00):
`.venv/bin/python -m scripts.night_orchestrator --tier T1 --out /home/mark/tmp/human-fly/claude/night-20261112`

Relaunch (11 November, 22:19): the first launch, a background task of the
Claude session, died when that session ended, and the machine then rebooted
at ~20:34. The orchestrator now runs as a transient user unit, independent of
the session (bounded by `RuntimeMaxSec`, 13 h; every GPU stage is still
deadline-bounded):
`systemd-run --user --collect --unit hf-night-20261112 -p RuntimeMaxSec=46800 -p WorkingDirectory=$PWD -p StandardOutput=append:<night>/stdout.log -p StandardError=append:<night>/stdout.log .venv/bin/python -m scripts.night_orchestrator --tier T1 --out <night>`
Stop it with `systemctl --user stop hf-night-20261112` (this unit only) or the
`HOLD` file. A reboot still ends it.

Night start failures (12 November, 01:00–01:22). The unit started on time,
then failed twice before any GPU work. (1) A systemd user unit's PATH lacks
`~/.local/bin`, so `aira` was not found (the orchestrator crashed at 01:00).
(2) After a relaunch, `load_warp` asserted that `LD_LIBRARY_PATH` starts
with `/usr/lib/wsl/lib`. The variable is not set in the interactive shell
either; the earlier CUDA-venv smoke test ran on CPU, which skips the check.
Gate A then failed in one second and the orchestrator fell through to T3. I
stopped the unit while T3 was still queued for memory admission, so no T3
work ran. Fixes:
- The orchestrator now starts at once when relaunched inside the window. It
  used to wait for the next day's 01:00.
- The unit environment sets `PATH=$HOME/.local/bin:...` and
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.
- GPU stage reservations are raised from 5–6G to 7G.

A real GPU smoke test (one PPO iteration, 256 worlds) passed at 01:21:
- 548 decisions/s
- 2.22 GB of VRAM in use
- 4.8 GB host peak (91 % of the old 5G reservation)

Working launch (started 01:22):
`systemd-run --user --collect --unit hf-night-20261112 -p RuntimeMaxSec=25200 -p Environment=PATH=$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -p Environment=LD_LIBRARY_PATH=/usr/lib/wsl/lib -p WorkingDirectory=$PWD -p StandardOutput=append:<night>/stdout.log -p StandardError=append:<night>/stdout.log .venv/bin/python -m scripts.night_orchestrator --tier T1 --out <night>`

Gates and the main-run OOM (12 November, 01:22–01:56):
- **Warm-up:** passed, 747 decisions/s.
- **Gate A:**
  - 256 worlds: 742 decisions/s, 2.30 GB of VRAM.
  - 512 worlds: 1,099 decisions/s, 2.95 GB.
  - 1024 worlds: failed (returncode 1).
- **Gate B (Warp vs native, 10 pairs):** passed. Back 4 vs 5, calm 10 vs 10, lateral 7 vs 5, wind 5 vs 6.
- **Main T1 at 512 worlds:** failed at iteration 8 on both attempts. In the first actor update after critic warm-up, `torch.sparse.mm` with 4,096-sample minibatches needed 600 MiB above the 2 GB PyTorch cap. Neither check could catch this:
  - The gate stages only ran critic iterations.
  - The CPU dry run has no cap.

  Halving the learning rate on restart could not help.
- **Fix:** the `--minibatch` default is now 1024 in `gpu_tracker` and `gpu_ppo`. A GPU smoke test at 512 worlds with critic warm-up 1 gave:
  - KL 0.0067, then 0.0018, at lr 1e-6
  - 3.72 GB of VRAM
  - 3.4 GB host peak
- **Relaunch at 01:56:** with `--skip-gates 256,512` (a new option), into a fresh folder. The gate report was copied to `gates-report.json`, and the failed attempts are kept in `night-20261112-gates-oom/`.

Main run check (04:37). The 01:56 run at lr 1e-6 with the reference layer at
×30 ran 569 iterations with no failures and no restarts:
- 3.74 GB of VRAM throughout; 620–2,060 decisions/s.
- No falls.

**It was not learning:**
- **Training rollouts:** reward per step rose from 0.70 to about 0.85 within
  50 iterations, then stayed flat. Marker error held at 0.08–0.096 m, and about
  45 % of clip episodes hit the tracking-loss limit throughout.
- **KL:** stayed at 0.0003–0.001, 20–60 times below the 0.02 early stop.
- **Reference layer:** mean |w| reached only 7.2e-4, so the policy barely uses
  the reference.
- **Native evaluations:** nine saves (iterations 52–507) all matched the zero
  baseline to within noise:

  | | Train completed | Train mean fraction | Dev completed | Dev mean fraction |
  | --- | --- | --- | --- | --- |
  | Zero baseline | 4/25 | 0.585 | 2/13 | 0.554 |
  | Saves 52–507 | 1–4/25 | 0.577–0.586 | 2–3/13 | 0.551–0.596 |

**Change:** the run was resumed from `ppo.pt` (04:31) at lr 3e-6 with the
reference layer at ×100 (3e-4). The orchestrator gained `--lr` and
`--ref-lr-scale` options, and its evaluator now skips saves that already have
a development-bank report. The pre-change optimiser state is kept as
`main-t1/ppo-0431-lr1e-6.pt`, and the 01:56 report as `report-run0156.json`.

## Night results (12 November, wrap-up 07:52)

**GPU use:**
- The GPU was used from 01:19 to 07:29 and has been idle since then (17 MiB
  at 07:52, no `hf-night-*` scopes). The unit finished at 07:30.
- Peak VRAM was 3.75 GB.
- The main tracker run trained for about 5 h 33 min at 512 worlds and about
  1,200 decisions/s on average, 18.7M decisions in all. The first run reached
  iteration 569 and was resumed from its iteration-553 checkpoint, so about
  0.25M of those decisions were repeated.
- 21 saves were each evaluated on the CPU simulator, on both clip banks.

**Restarts and failures (all of them):**
- 01:00: the unit could not find `aira` on its PATH.
- 01:19: `LD_LIBRARY_PATH` was not set.
- 01:42 and 01:46: out of GPU memory in the first actor update (minibatch
  4,096).
- 04:38: a deliberate restart at lr 3e-6 with the reference layer at ×100.

**Gate A at 1024 worlds:** failed in `ResidentResetBank`, because the reset
needs 0.99 GB of temporary payload, more than its budget allows.

**CPU-simulator evaluation** (training bank 25 starts, development bank 13
starts, including one teacher-walk start each):

| Save | Train completed | Train mean fraction | Train marker error (m) | Dev completed | Dev mean fraction | Dev marker error (m) | Teacher walk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero baseline | 4/25 | 0.585 | 0.221 | 2/13 | 0.554 | 0.200 | 100 % |
| 00052–00553 (lr 1e-6, ×30) | 1–4/25 | 0.577–0.586 | 0.221–0.224 | 2–3/13 | 0.551–0.596 | 0.199–0.207 | 100 % |
| best dev, 00088 | 2/25 | 0.577 | 0.223 | 3/13 | 0.596 | 0.207 | 100 % |
| 00614–01143 (lr 3e-6, ×100) | 2–4/25 | 0.581–0.607 | 0.224–0.227 | 1–3/13 | 0.573–0.610 | 0.204–0.212 | **lost** (13–15 % train, 42–47 % dev) |

Per-save rows are in `<night>/native-summary.txt`. Mean fraction is the clip
average, excluding teacher walk. No save fell.

**Verdict: no save is adopted.**
- **The lr 1e-6 run never left the zero baseline.** Its best development save,
  00088, has one more completed clip than the baseline but a worse marker
  error, so the difference is within noise.
- **The 04:38 learning-rate change was harmful.** After it, every save broke
  the requirement that teacher walk stays at 100 %.
  - Training rollouts lost teacher walk 87 % of the time, against 4 % before.
  - Reward per step fell from 0.85 to 0.63, and marker error rose from 0.09 to
    0.17 m.
  - The clip fractions rose slightly (0.58 to 0.60 train, 0.55 to 0.60 dev),
    but completions and marker error did not improve.
  - KL sat at the 0.02 stop in every iteration. So the KL early stop does not
    stop the policy drifting over many iterations: the stop is per update, but
    the drift adds up across updates.
- **What the run shows:** PPO from a zero-initialised reference input has
  little gradient signal for clip tracking.
  - In about 70 % of clip episodes the tracking error passes 0.4 m whatever
    the learning rate.
  - A rate high enough to move the reference layer destroys the walking skill.
- **Pre-change state kept:** `main-t1/ppo-0431-lr1e-6.pt`.
