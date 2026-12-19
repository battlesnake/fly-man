# Daytime Gentle GPU authorised — 28 November 2026, 13:13 Europe/Tallinn

At 13:13 Europe/Tallinn, the user wrote: "If you can run desktop-safe now, then continue :) Good job :) Also consider if there are better approaches we could take too."
Daytime and overnight GPU work are authorised strictly under `GentleGpuPacer` (`human_fly/gentle_gpu.py`): `use_cuda_graph=False` always, synchronized micro-bursts (`5` substeps max per burst, `>= 3.5 ms` mid-step sleep, `>= 8–9 ms` post-step/minibatch sleep, `<= 25–35%` `/dev/dxg` sync duty), `worlds <= 256`, `minibatch <= 256`, `train_bc batch <= 1024`, VRAM `< 4.5 GB`, bounded timeouts, and active `WddmStallError` circuit-breaker.

---

# Gentle GPU re-authorised — 28 November 2026, 03:20 Europe/Tallinn

The user authorised continuing GPU work provided it will not lock up the desktop. All GPU jobs must use `GentleGpuPacer` (`human_fly/gentle_gpu.py`): zero CUDA graph capture, `< 2 ms` synchronized micro-bursts (5-substep splits, `worlds <= 256`, `minibatch <= 256`, `train_bc batch <= 1024`), explicit `/dev/dxg` queue drain + `3–8 ms` host sleep (`<= 35%` GPU duty), and the `WddmStallError` stall circuit-breaker.

---

# Archived GPU HOLD — 28 November 2026, 02:14–03:20 Europe/Tallinn

At 02:13 Europe/Tallinn, the user reported via SSH: "nice progrss. halt jt now, desktop became unresponsive. im sending this via ssh."
All project jobs (`hf-dapg-run1b` GPU and `hf-sweep-biomech-v2` CPU) were killed immediately.
**No project GPU or heavy work until the user explicitly gives an all-clear.** Do not use `wp.ScopedCapture` / CUDA graph capture on this WSL2/WDDM machine.

---

# GPU hold RELEASED — 6 November 2026, 19:09 Europe/Tallinn

The user explicitly said: “you may resume work including using GPU with duty
cycle”. Heavy GPU work may resume with the verified5ms work /10ms synchronized
pause schedule, bounded runtime, allocator and aggregate monitoring below10GB
(9GB watchdog target). Keep the stricter8GB overnight budget and existing
shutdown deadlines when applicable. Newly permitted GPU use does not qualify an
untested pacing path; the common fitter remains unqualified for daytime until
its actual path is checked. No failed actor or closed campaign is resumed.

At19:09 both owned host AIRA running/queued sections were empty; GPU compute query
empty and no project worker service active. No job is launched just to consume
GPU capacity. Next work is the separate teacher reference-target interface.
Research/ideation and Claude consultations remain authorized. Check later messages
for another hold. `ops/work-paused.md` remains the archived, resumed full-work pause.

---

# Archived GPU-only gaming hold — 6 November2026,15:23–19:09

At15:23 Europe/Tallinn, the user said: “Gonna game for a bit, no GPU use for a
few hours.” They then explicitly confirmed that continued research and ideation,
including Claude consultations as needed, are fine.

**No Human Fly GPU use until the user gives an all-clear or a definite end time.**
The approximate duration is not an automatic restart deadline. This includes
CUDA, light GPU tasks, hardware rendering and hardware encoding. Existing night
and paced daytime permissions are temporarily overridden; alarms do not release
this hold. CPU-only research/planning and modest bounded CPU work remain allowed.
Use CUDA-hidden workers and software rendering if needed; preserve desktop
responsiveness. Do not stop unrelated users' jobs or the user's game.

At15:23, BOTH owned AIRA running and queued sections were empty, and the GPU
compute-process query returned no allocations. No project GPU job needed stopping.
The two old failed systemd units are historical; no Human Fly worker service was
running. Daily timers only deliver messages and remain subject to this hold.
Verification receipt: `artifacts/runtime/gpu-hold-20261106.json`.

`ops/work-paused.md` stays unchanged: this is a GPU-only hold, not a full-work
pause. Continue from the completed Claude assessment and current handoff without
restarting completed physical experiments, predictors or fitting campaigns.

---

# Archived GPU-only gaming hold — 4–5 November

User instruction received 4 November 2026, approximately 22:21 Europe/Tallinn:
hold off any GPU-using work until 01:00 while the user games.

**No project GPU work before 2026-11-05T01:00:00+02:00 (Europe/Tallinn).**
This includes CUDA, hardware rendering and hardware video encoding, even light
work. The usual 00:30 nightly start does not override this hold. CPU-only work
and its bounded completion reviews remain authorized, with modest desktop load.

At 22:22, both AIRA running and queued sections were checked. The only owned
job is the CPU-only broad-mocap continuation; no queued owned jobs and no owned
compute or graphics GPU allocations were found. No process needed stopping.
Evidence: `artifacts/runtime/gpu-hold-20261104.json`.

After 01:00 the existing GPU authorization and aggregate budgets apply, subject
to any later user instruction. This hold does not extend the 08:15/08:25/08:30
overnight wind-down deadlines or change the fixed training endpoint.

The historical full-work pause marker `ops/work-paused.md` is unchanged so the
active CPU completion watcher remains valid. Read this hold and current user
messages before any GPU launch, including from a scheduled prompt.
