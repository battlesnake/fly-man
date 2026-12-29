# Human Fly working instructions

## Cloud GPU & No-Colab Policy — 30 November 2026, 00:59 Europe/Tallinn

At 00:38 and 00:59 the user instructed:
- **STRICT ACCOUNT BOUNDARY: NEVER use the work (`fastest.ee`) GCP account, projects, or credits.** `human-fly` is strictly a personal side-project; use **ONLY** the user's personal Google account (with the Google AI Ultra subscription).
- **NO Google Colab usage in this project** (`google-colab-cli` uninstalled; respect Colab's interactive-only Terms of Service strictly).
- **GCP Compute Engine GPU VMs authorised ONLY on the personal Google Cloud Developer Program account/credits:**
  - Default to **NVIDIA L4** (`g2-standard-*`, Spot preferred) for most unthrottled Cloud GPU work (`--cloud-unthrottled`, `use_cuda_graph=True` allowed ONLY on non-WSL2 Linux datacenter VMs).
  - Reserve **NVIDIA A100** (`a2-highgpu-1g`) strictly for high-confidence runs where we are very confident we will learn something useful or achieve a major breakthrough.
  - Always set a hard auto-shutdown deadman timer on every Cloud VM and explicitly stop/delete VMs immediately when a run finishes so zero idle GPU billing ever occurs.

## Daytime Gentle GPU authorised — 28 November 2026, 13:13 Europe/Tallinn

At 13:13 the user wrote: "If you can run desktop-safe now, then continue :) Good job :) Also consider if there are better approaches we could take too."
Daytime and overnight GPU work are authorised **strictly under the Mandatory Desktop-Safe Gentle GPU rules below** (`use_cuda_graph=False` always, `GentleGpuPacer` keeping `/dev/dxg` sync duty `<= 25–35%` with `>= 3.5 ms` mid-step and `>= 8–9 ms` post-step/minibatch host sleeps after `wp.synchronize()` + `torch.cuda.synchronize()`, `worlds <= 256`, `minibatch <= 256`, `train_bc batch <= 1024`, whole-device VRAM `< 4.5 GB`, `WddmStallError` circuit-breaker active, and bounded job timeouts). If any desktop stutter or stall ever appears, halt GPU jobs immediately.

## Gentle GPU re-authorised — 28 November 2026, 03:20 Europe/Tallinn

At 03:20 the user wrote: "Continue working on GPU if you can, but in a way that won't lock up the rest of the desktop."
(Context provided at 02:46: Ryzen 9 9950X3D Radeon iGPU drives the monitor, but WSL2 `/dev/dxg` VMBus DPCs + `dwm.exe`/WSLg cross-adapter locks freeze the desktop if the RTX 5080 receives long non-preemptible WDDM packets.)
**Mandatory desktop-safe GPU rules for all Human Fly GPU runs:**
1. **NEVER use CUDA graph capture** (`use_cuda_graph=False` always).
2. **Use `GentleGpuPacer` (`human_fly/gentle_gpu.py`)** on every GPU loop: split Warp 20 ms decisions into 5-substep micro-bursts (`< 1.5–2 ms` each) with full `wp.synchronize()` + `torch.cuda.synchronize()` + host `time.sleep` (`>= 3 ms` mid-step, `>= 8 ms` post-step and post-minibatch) so `/dev/dxg` VMBus drains completely over 100 times/s (`<= 35%` GPU duty cycle).
3. Keep batch/world sizes modest (`worlds <= 256`, `minibatch <= 256` in Warp PPO/DAPG; `batch <= 1024` with synchronized `8 ms` yield per step in `train_bc`), VRAM `< 4.5 GB`, and keep the `WddmStallError` circuit-breaker enabled so any driver stall aborts before desktop lockup.

## GPU HOLD — 28 November 2026, 02:14 Europe/Tallinn (superseded at 03:20 by Gentle GPU rules above)

At 02:13 the user wrote via SSH: "nice progrss. halt jt now, desktop became unresponsive. im sending this via ssh."
All Human Fly jobs (`hf-dapg-run1b` and `hf-sweep-biomech-v2`) were immediately killed (`aira confine --kill ... --steal`).
**NO GPU WORK (even inside 01:00–08:00) until the user explicitly re-authorises it.**
Root cause note: `WarpFastBackend` used `wp.ScopedCapture` / `wp.capture_launch` to fuse 10 `mjw.step` physics substeps + kinematic refresh (~400 kernels) into a single monolithic CUDA graph launched 64 times per rollout (~4,255 decisions/s), submitting long non-preemptible WDDM command buffers that starved the Windows desktop compositor (`dwm.exe`). Do **not** use CUDA graph capture (`use_cuda_graph=True`) on this WSL2/WDDM host, and launch nothing until the user gives an all-clear.

## Daytime GPU trial authorised — 27 November 2026, ~10:30

The user wrote: "Try running GPU during the day too, I changed some bios settings so it might not be problematic any more".
This lifts the 9 November hold **as a staged trial, not an open permission**: launch only through
`human_fly.runtime --gpu-day-trial` (unpaced, night VRAM budget 7/8 GB, at most 30 minutes per job, needs
`HF_DAY_GPU_TRIAL=<today's date>` in the environment, so each day's use is re-stamped by the agent only while this trial stands).
Stage 1: one 10-minute job with a stall probe (`nvidia-smi` latency every 10 s). Stage 2 (longer or back-to-back jobs) only after the user
reports no desktop stutter. If the user reports any freeze or lag, stop all GPU work at once (`aira confine --kill <name>`), set the
trial back to "held" in this file and tell the user. The night window (01:00–08:00) is unchanged.

**Status: HELD at stage 1 (27 November 2026, ~12:15).** The user reported on the 10:22–10:33 job: "daytime gpu seemed fine. machine a
little laggy but not locking up like previously". No freeze, but lag was reported, so by the rule above no stage 2 and no further daytime
GPU job until the user says to go on (for example "mild lag is acceptable, continue"). Stage 1 measurements: median 372 decisions/s, VRAM
2.2–2.8 GB, `nvidia-smi` latency usually 0.1 s but 13 of 62 samples over 0.5 s (maximum 1.58 s). The machine was also heavily loaded by
other sessions' CPU jobs at the time (aira `cpu_pressure_some_avg10` 70), so the lag cannot be assigned to the GPU alone.

## GPU update — 10 November 2026, 05:25

The user wrote: "run on CPU now since GPU isn't available until 0100" and then
"(GPU hours: 0100-0800)". Standing GPU window: **01:00–08:00 Europe/Tallinn**,
overnight `--gpu` path, jobs bounded to release the device before 08:00. No
daytime GPU (the 9 November desktop-lockup hold still applies outside the
window). The 05:25 request was CPU-only, so no GPU was used after it that night.

## GPU re-authorised tonight — 10 November 2026, 01:37, until 08:00 (superseded at 05:25)

The user wrote: "You may use the local GPU RTX 5080 also until 0800." This lifts
the hold below for tonight only; all GPU work must have finished and released
the device by **08:00 Europe/Tallinn on 10 November**. Use the overnight
`--gpu` supervisor path with in-process telemetry and the 8 GB overnight VRAM
budget. After 08:00 the hold below applies again until the user says otherwise.

## GPU hold — 9 November 2026, ~17:30 (desktop lockup)

Paced daytime GPU training (5 ms/10 ms duty cycle) froze the Windows desktop on
9 November. **No GPU work until the user explicitly re-authorises it.** This
supersedes the duty-cycled GPU permission below. See
`ops/gpu-desktop-lockup-20261109.md`. CPU work is unaffected.

## Work resumed with GPU duty cycling — 6 November 2026, 19:09 Europe/Tallinn

The user explicitly resumed work, including GPU use **with duty cycling**.
The15:23 gaming hold is released. Resumed heavy GPU work must use verified
5ms work /10ms synchronized pauses, the bounded `--gpu-daytime` path, allocator
limits and aggregate monitoring below10GB (9GB watchdog target). Do not treat
this permission as qualification of a new learner's pacing or resume failed
weights. Retain the stricter8GB overnight budget and shutdown deadlines where
applicable. Research/ideation and Claude consultations remain authorized.

## Archived GPU-only gaming hold — 6 November 2026, 15:23–19:09

The user was gaming and requested **no GPU use for a few hours**. No exact release
time was specified: keep project GPU work off until the user gives an all-clear
or a definite end time. This includes CUDA, light GPU work, hardware rendering
and hardware video encoding, and overrides normal daytime/night GPU permissions.
Check [the current hold](ops/gpu-hold.md) and latest messages before any launch.
The user explicitly permits continued research and ideation, including Claude
consultations as useful. Modest CPU-only work remains authorized; preserve
desktop responsiveness. Do not stop unrelated jobs or turn this into a full-work
pause. Scheduled alarms do not lift the GPU hold.

## Archived GPU hold — expired 5 November 2026, 01:00 Europe/Tallinn

Historical instruction: do not launch any project GPU work before
**2026-11-05 01:00 Europe/Tallinn**, including CUDA, GPU rendering and hardware
video encoding. This overrides the normal 00:30 night start for this date.
CPU-only work may continue with modest resource use. See
[the temporary hold](ops/gpu-hold.md). After expiry, existing budgets and time
limits apply; check for any later pause first. Do not stop unrelated jobs.

## Work resumed — 3 November 2026, 01:31 Europe/Tallinn

The user explicitly resumed work after the gaming pause. Continue research,
iteration and training under the limits below. The primary objective is stable
feedback and task progress under unpredictable disturbances; teacher resemblance
and exact trajectory matching are secondary. Separate simulator repeat
sensitivity from controller fragility. Preserve historical evaluations and use
physical task/recovery outcomes to decide whether changes improve the controller.
See `ops/work-paused.md` for the archived pause state and latest progress for work
completed since resumption.

## Work authorization and GPU hours

- The user updated the unthrottled intensive RTX 5080 window on **2026-10-30**
  to **00:30–08:30 Europe/Tallinn**. Modest CPU/light GPU work and ordinary
  rendering/transcoding remain permitted during the day.
- **Paced heavy daytime GPU training is also authorized** if aggregate project
  VRAM stays below **10,000,000,000 bytes** and the loop frequently yields the GPU.
  Use the verified `--gpu-daytime` supervisor path with bounded jobs and a 9 GB
  watchdog target. On **2026-11-01**, the user chose **5 ms work / 10 ms pause**
  for daytime after reporting no noticeable desktop impact. These are now the
  `--gpu-daytime` defaults. The user also confirmed unthrottled GPU use during
  the night window: use `--gpu`, with pacing disabled, under the overnight limits.
  Every pause must follow CUDA synchronization, and work targets are cooperative.
  A host sleep without draining queued CUDA work is insufficient. Preserve desktop
  responsiveness; reduce batch size or increase pauses if needed.
- For the autonomous overnight batch, start winding down at 08:15, release GPU
  compute resources and finish its report before 08:30. Check actual local time;
  do not hard-code a UTC offset. Explicitly requested daytime work may continue.
- During the window, all project processes together may use at most **8 GB of
  VRAM on the local RTX 5080**, including rendering and CUDA overhead. Treat this
  conservatively as 8,000,000,000 bytes; aim below 7 GB to leave headroom.
- Before the first GPU experiment, establish allocator limits, aggregate process
  monitoring, and a project-only shutdown path. A framework allocator limit or
  AIRA reservation alone is not proof of total VRAM usage. If the budget cannot
  be maintained, use CPU or a smaller experiment. Do not use other GPUs or paid
  compute without separate authorization.
- Bound every long-running job with a timeout. Overnight GPU compute must finish
  by 08:25 with shutdown margin; separately authorized paced daytime jobs have
  their own bounded deadlines. CPU jobs can run outside that window. Checkpoint
  periodically and do not leave unbounded or detached training jobs running.
- Continue from the repository plans and record actual results, failures,
  next steps, and artifacts in `docs/progress.md` as implementation begins.
- Do not spawn sub-agents unless explicitly authorized separately.

## Biomechanics and learning objectives

- The user's **2026-11-01** priority is mechanics-based recovery: desired COM
  momentum, feasible foot placement/timing, and coordinated shoulder/arm/torso
  motion. Read [biomechanics recovery](docs/biomechanics-recovery.md) before the
  next objective or observation experiment.
- Use human balance strategies to generate testable objectives, accounting for
  gait phase, active contacts, friction and reach. Permit temporary arm/trunk
  counter-rotation; neither exact teacher poses nor zero angular momentum at
  every instant is the objective. Internal arm motion redistributes momentum;
  external ground/contact forces provide whole-body braking.
- Preserve the retained controller, calm gates and final-test separation. Verify
  measurement timing before using the new momentum diagnostics in learning, and
  distinguish physical hypotheses from measured recovery improvements.

## Heavy job execution

Run all heavy local commands (unit tests, CPU MuJoCo evaluations, viewer bundle builds, Playwright browser checks, and Gentle GPU training) through `Makefile` targets or `scripts/run_confined.sh <profile> -- <cmd>`, OR pass explicit resource flags directly to `aira confine`. Never omit RAM/VRAM quotas or use `--priority high` for long jobs, and periodically check `make confine-stats` / `make confine-budget` to right-size limits.

Profile quotas (overridable via `MEM_RESERVE`, `MEM_MAX`, `VRAM`, `CPUS`, `TIMEOUT`, `JOB_NAME`):
- `compile`: `--memory-reserve 1G --memory-max 2G --cpus 2 --timeout 5m` (`make py-compile`)
- `test`: `--memory-reserve 2G --memory-max 4G --cpus 4 --timeout 20m` (`make test`, `make test-core`)
- `eval-cpu`: `--memory-reserve 4G --memory-max 6G --cpus 4 --timeout 35m` (`make eval-cpu CMD='...'`)
- `viewer`: `--memory-reserve 6G --memory-max 9G --cpus 4 --timeout 45m` (`make viewer ARGS='...'`)
- `playwright`: `--memory-reserve 2G --memory-max 4G --cpus 4 --timeout 10m` (`make playwright ARGS='...'`)
- `vision-gpu`: `--memory-reserve 4G --memory-max 6G --vram 4G --cpus 4 --timeout 60m` (`make vision-gpu ARGS='...'`)
- `train-gpu`: `--memory-reserve 6G --memory-max 10G --vram 4500M --cpus 4 --timeout 60m` (`make train-gpu SCRIPT=... ARGS='...'`)

## Temporary files

Use a task-specific directory under `/home/mark/tmp`, which points at the scratch
disk. Do not put task files at its top level or under `/tmp`. If expected older
temporary files are missing after the disk migration, inspect `/home/mark/tmp-old`.
Keep durable source, documentation, and manifests in this repository.

## Schedule

See [overnight operation](docs/overnight-operation.md). The local timers wake this
existing conversation; they do not grant additional permissions or GPU capacity.
