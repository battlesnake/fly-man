# Work hours and overnight operation

**Current authorization, 2026-10-30:** unthrottled GPU training may run from
**00:30 to 08:30 Europe/Tallinn**, retaining the 8 GB overnight project budget.
The user also permits heavy daytime training with **less than 10 GB aggregate
project VRAM and frequent GPU yields**. The explicit `--gpu-daytime` path uses
instrumented imitation/PPO entry points, CUDA synchronization and 10 ms sleeps
after approximately 5 ms of work. It stops at a conservative 9 GB whole-device
bound (7 GB during the overnight window), limits jobs to 30 minutes and retains
project-only shutdown. This is cooperative block-boundary pacing; a single kernel
cannot be preempted by a Python sleep. Logs record block durations and actual
pauses. Start small and preserve desktop responsiveness.

On **1 November**, the user selected **5 ms work / 10 ms pause** as the daytime
policy after reporting no noticeable desktop impact. These are now the defaults
for `--gpu-daytime`, equivalent to `--gpu-work-ms 5 --gpu-pause-ms 10`. The user
also confirmed unthrottled use during the overnight window: `--gpu` disables
pacing while retaining the time and VRAM guards. Positive work targets up to 20 ms and
pauses from 1–1000 ms are supported, only with `--gpu-daytime`. Every pause still
follows CUDA synchronization; the targets are cooperative block-boundary values.
See progress.md for the latest outcome rather than assuming all profiles work
equally well under shared-machine load.

The 20/5 ms trial stopped on a telemetry timeout after 2,000 saved updates;
5/10 ms remains the completed profile with positive user feedback. Keep the
telemetry guard enabled while investigating why the queries sometimes stall.

The timed autonomous batch still winds down at **08:15**, ends compute by **08:25**
and finishes by **08:30**. Daytime permission does not silently extend that batch.

**Clarification on 2026-10-29:** the time restriction applies to intensive RTX
5080 computation. Modest CPU and light GPU work, ordinary rendering and video transcoding
may run during the day; avoid workloads that make the desktop unresponsive.
The daily alarms still schedule an autonomous overnight batch. The earlier
interpretation restricting all project work to nighttime is superseded.

The runtime supervisor now permits bounded CPU jobs at any hour. Its `--gpu`
mode remains reserved for overnight GPU compute, and `--verify-cpu` monitors
aggregate scope VRAM and stops if any GPU allocation appears. Viewer export and
automated browser rendering currently use CPU/SwiftShader with that check.
Use `--overnight` for CPU jobs belonging to the autonomous overnight batch, so
they also recheck the window after AIRA admission and receive the shutdown cutoff.
GPU jobs count whole-device total-minus-free memory as a conservative upper bound,
including graphics, compute and driver reservation/context overhead. Since the
1 November live pacing test, they use the selective UUID/total/free query and
require **exactly the authorized GPU** in the inventory; additional or missing
devices fail closed. This limits the query to required memory counters, but both
full XML and selective queries timed out during the initial live tests; the
change alone did not fix that failure. Unreadable counters or a query
exceeding three seconds still stop the job. CPU-only checks retain the XML path
to account for owned graphics/compute PIDs across devices. Unrelated GPU activity
may stop our job early; the supervisor never stops unrelated jobs.

The user updated the autonomous window on **2026-10-30** to **00:30–08:30
Europe/Tallinn**, with up to **8 GB VRAM on the local RTX 5080** during those hours.
Treat this as a nightly window until changed or the project is finished. The
machine must be powered on, and the local Codex service/authentication available.

## Alarms

On4 November the mocap pilot added a bounded, pause-aware completion watcher
(`scripts/mocap_review_alarm.py`) using the same conversation and existing
queue mechanism. It watches one explicitly bound runtime/segment, not arbitrary
jobs. The `codex queue --resume --thread ... --message ...` behavior was rechecked
against the [official CLI reference](https://learn.chatgpt.com/docs/cli/reference)
using the OpenAI Docs skill. Receipts live with the pilot. This does not change
the nightly schedule or grant further resources; see latest progress for the
watcher's actual status.

The repository supplies two user-systemd timers:

| Timer | Estonia time | Action |
| --- | --- | --- |
| `human-fly-start.timer` | 00:30 daily | Queue a continuation into this project conversation |
| `human-fly-wrap-up.timer` | 08:15 daily | Queue checkpoint, cleanup, and report instructions |

The schedule was changed on **2026-10-30** at the user's request. The installed
units link to `ops/systemd`; prompt delivery is recorded in the service journal.
After reloading, both timers were active with next triggers **31 October 00:30
and 08:15 EET**. The persistent wind-down timer also caught up its newly scheduled
08:15 occurrence during the reload; that reminder does not stop separately
authorized daytime work. No new thread or model override is used.

The [alarm script](../scripts/nightly_alarm.py) uses `Europe/Tallinn`, including
daylight-saving transitions. A missed start may catch up only before 08:15; a
missed wrap-up may also deliver a late cleanup reminder without authorizing work. Each resumed turn must check time again
because a queued message may be processed later than it was sent.

The existing conversation ID is pinned in the script. No model override, new
conversation, or additional permissions are requested. The CLI's `codex queue`
command is listed in the [official command reference](https://learn.chatgpt.com/docs/developer-commands#command-overview);
the installed CLI's help was also checked. These are local operating-system alarms,
not hosted ChatGPT scheduled tasks.
The unchanged `codex queue --thread … --message …` integration was rechecked
against the [official CLI reference](https://learn.chatgpt.com/docs/cli/reference)
on 30 October using the OpenAI Docs skill.
On 31 October the handoff prompt was changed to read the recorded checkpoint
decision rather than permanently naming the old 250k initializer. The existing
queue invocation was checked against the
[official command documentation](https://learn.chatgpt.com/docs/developer-commands#codex-queue);
the timer schedule and delivery mechanism remain unchanged.

The timer units and prompts are in [ops](../ops/nightly-start.txt). To inspect the
installed alarms and delivery logs:

```sh
systemctl --user list-timers 'human-fly-*' --all
systemctl --user status human-fly-start.timer human-fly-wrap-up.timer
journalctl --user -u human-fly-start.service -u human-fly-wrap-up.service
```

To disable both alarms:

```sh
systemctl --user disable --now human-fly-start.timer human-fly-wrap-up.timer
```

## Work and resource limits

These alarms deliver instructions; they are **not a GPU memory limiter or a
process-killing watchdog**. Before launching training, implement and verify the
job timeout and VRAM controls required by [AGENTS.md](../AGENTS.md).

- Count aggregate project usage, including rendering, CUDA contexts, and all
  worker processes. Overnight use 8,000,000,000 bytes as the conservative maximum,
  with an operating target below 7 GB; separately authorized paced daytime work
  uses the 10 GB limit and below-9 GB target. Leave unrelated workloads alone.
- Start small and measure. Framework allocation limits cover only their own
  allocations; reservations and polling do not guarantee a strict hardware cap.
  If the combined budget cannot be maintained, choose a smaller job or CPU.
- Stop starting intensive GPU experiments at 08:15. Bound those jobs to finish
  by 08:25, with enough grace to release their resources before 08:30. Finish the
  autonomous overnight batch and report; explicitly requested CPU/daytime
  rendering and paced GPU training have separate authorization.
- Checkpoint periodically, keep a project-only cleanup mechanism, and verify no
  owned compute survives the window. Never leave unbounded detached jobs.
- Use `aira confine` for heavy commands and a task-specific scratch directory
  under `/home/mark/tmp`. Preserve the machine's approval and sandbox settings.

## Initial overnight milestone

Stage 0 and the articulated teacher are verified. The current priority is
[whole-body recovery and steering](whole-body-control.md), now including
[randomized repeated pushes](multi-push-recovery.md). Continue from
`configs/retained-controller.json` and the latest progress entry; rejected RL
branches must not be resumed as if promoted. Preserve resource controls. The existing estimates
for larger GPUs are research budgets, not authorization to rent hardware or exceed
the local limit. Full-connectome training on this allowance is unproven.

Write evidence, outputs, remaining problems, and the next concrete step to
`docs/progress.md` when implementation starts. Keep the conversation updated and
finish with a concise nightly report.

## CUDA preparation status

The CPU environment is preserved. On **30 October at 02:26**, the separate
`/home/mark/tmp/human-fly/venv-cuda` environment passed its actual RTX 5080 numerical
and allocator preflight. `scripts/install_cuda.py` installed official PyTorch
2.10.0+cu128 wheels and wrote `requirements-cuda.lock` after dependency checking.
`scripts/check_cuda.py` verified graph forward/backward and rejection of an
oversized allocation. Evidence is `artifacts/verification/cuda-preflight.json`.
The first GPU attempt failed closed on unreadable per-process telemetry; the
successful retry used the conservative whole-device accounting described above.
Framework caps remain separate from that monitor. Daytime intensive GPU work
requires the additional verified pacing path; setup alone does not enable it.

`human_fly.cuda.configure_allocator` now installs and checks a small PyTorch cap;
its refusal/cap arithmetic has CPU mock tests. This is not hardware validation.
`scripts/check_cuda.py` is a tiny compiled-graph forward/backward comparison and
allocator-OOM check, with a 512 MB PyTorch limit. It is gated by the existing
overnight GPU supervisor, which separately counts context and other allocations.
The helper does not authorize a heavy daytime workload. Although the user permits
light GPU use, this initial compute preflight deliberately retains the night gate.

The following commands document the completed setup checks. Do not reinstall or
repeat preflight on each alarm unless dependencies, hardware or guards change.
For reproduction, first check actual time and the latest progress record:

```sh
aira confine --name human-fly-cuda-install --owner human-fly --memory-max 3G --timeout 900s -- \
  python -B -m human_fly.runtime --verify-cpu --seconds 840 -- python -B -m scripts.install_cuda
aira confine --name human-fly-runtime-check --owner human-fly --memory-max 256M --timeout 30s -- \
  python -B -m scripts.check_runtime
aira confine --name human-fly-cuda-check --owner human-fly --memory-max 3G --vram 2G --timeout 90s -- \
  python -B -m human_fly.runtime --gpu --seconds 60 -- \
  /home/mark/tmp/human-fly/venv-cuda/bin/python -B -m scripts.check_cuda
```

Choose shorter timeouts near shutdown. Confirm aggregate runtime peak usage and
resource release, and preserve failures. The imitation learner now accepts
`--device cuda:0`, caps its PyTorch allocator at 2 GB, keeps the dataset on CPU
and copies only batches to CUDA. The CPU path is the default. CUDA training,
checkpoint loading and canonical CPU evaluations have now completed; see
[measured resources](resources.md) and [progress](progress.md). The separate
[physical recovery PPO loop](recovery-learning.md) also executes under these
guards. Successful execution is not evidence of a robust recovery policy.


4 November verification: the installed `codex queue --help` and the
[official CLI reference](https://learn.chatgpt.com/docs/developer-commands?surface=cli#codex-queue)
confirm the existing same-thread `queue --resume` interface. A successful queue
exit alone does not prove resume succeeded: inspect stderr for its warning and
preserve the delivery receipt. The longer-credit completion notice was actually
processed in this conversation; retain that evidence separately from future
alarm arming. The prefix watcher now explicitly permits the declared wide-actor-
batch root and states its distinct 3,072→4,096 qualification. No new thread,
model change, goal or additional authorization is created by these notices.
For further CPU work in this autonomous overnight batch use runtime
`--overnight --verify-cpu`, so admission after the window refuses work and the
actual runtime deadline is bounded by 08:25. Monitor/cancel queued AIRA jobs
at winddown as their admission waits precede AIRA's admitted-runtime timeout.

### Selective CPU accounting and supervisor-exit alarms, 4 November

A repeated full-XML timeout stopped the coordinate experiment after40,960
optimized decisions. `--verify-cpu-selective` now offers an explicitly qualified
alternative: verify the single authorized UUID/PCI identity, then query only its
PIDS section. It includes graphics, compute and other process types, keeps the
three-second limit per query, and refuses missing/malformed/unknown owned memory.
There is no blind retry. The legacy XML mode and whole-device GPU watchdog remain
available and unchanged. This is a limited measured repair, not a guarantee that
future driver queries cannot stall.

NVIDIA documents [selective queries and process accounting](https://docs.nvidia.com/deploy/nvidia-smi/index.html).
The local driver reports WDDM process memory as unavailable. The live16MiB CUDA
probe therefore verifies **refusal**, agreeing with XML, rather than inventing a
per-process byte count. GPU-mode supervision independently bounds whole-device
VRAM, including driver/context overhead. After probe exit, CPU-owned accounting
returns zero. The strict parser accepts only qualified text formats; a future
format change causes refusal and review.

Completion watchers can bind `--runtime-record` to the actual new supervisor log.
They wake on an early runtime finish or a vanished/reused supervisor identity,
even when the learner writes neither result nor failure. A partial final JSON
write is tolerated. Such an alarm is an interruption review, never an endpoint
or permission to resume a failed actor. Pause cancellation and idempotent delivery
remain in place. Each new segment must use its own runtime binding and receipt.


On 4 November at 06:09, the independently qualified conditional-coordinate run
started fresh under CPU supervision. Its completion watcher is explicitly bound
to runtime `20261104T060951-1333407.jsonl`, and its service is verified active,
with deadline 07:49:51 Tallinn. It wakes on result/failure or early supervisor exit
and cancels after a later pause. See its `review-alarm-armed.json` receipt and the
latest progress before launching anything. This does not extend the overnight
08:15 wind-down / 08:25 job deadline / 08:30 reporting limits. A checkpoint from a
normal deadline can continue only to the same endpoint; failures cannot resume.


The 4 November temporal-coordinate watcher delivered at07:14:51 on actual
completion. Its fixed endpoint and physical review are now complete/rejected;
there is no valid continuation or pending conditional endurance for that actor.
The subsequent frozen mechanics audit and saved-trace/browser review are complete.
Read latest progress before treating any earlier active-job description as current.
The 08:15 wind-down and 08:25 cutoff still apply to this batch.
