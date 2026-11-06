# Bounded CUDA timing attribution, not a qualification retry

The original GPU check remains FAILED and all its tensors excluded from
production. Its12 optimizer updates and exact restore are complete and must not
be repeated. The saved metadata-only audit preserves original bytes and produces
a plain-string CPU result without rerunning inference. No physical collection.

One new diagnostic `scripts.profile_task_sac_cuda` uses fresh seed71107031 actor /
71107032 critics, the same real graph and52 saved engineering inputs. Exactly two
discarded updates, batch16, same gamma.999/initialalpha.001/objective/optimizer and
five pacing phases. No failed checkpoint initializes these updates. Capture both
CPU and CUDA profiler events from the first update; do not discard cold costs.
Record CPU phase ranges and kernel durations/union activity within those ranges.
Profiler overhead is explicit: this can identify host gaps versus kernel work
in THIS probe, not establish the precise cause of the previous run or production
desktop latency. Missing CUDA events means attribution is incomplete, never a pass.

Then complete ONLY the missing four-frame deterministic GPU/CPU action comparison
using the original frozen engineering cpu-inference-input.pt and the audited
cpu-actions-safe.pt. The frozen model is inference-only; no optimizer is attached
or training resumed from it. Save actual GPU actions so another metadata error
cannot lose this evidence. No CPU inference or completed optimization is repeated.
This is diagnostic use of discarded weights, not failed-model continuation,
production initialization, model selection or skill evaluation.

The fixed profile runtime wrapper accepts only an optional --dry-run. A sealed
request binds all sources, the verified failure audit and pause/hold hashes.
It reuses the earlier tested qualification arguments and unchanged supervisor,
with only the fixed diagnostic module and120s bound. Temporary in-process
registration admits this diagnostic only. 5ms/10ms synchronized pacing stays,
3GB allocator,7GB whole-device watchdog/8GB cap,host6GiB/VRAM4GiB AIRA reservation.
Night-only and existing cleanup/compute lock; no global allowlist/source edits.

Root artifacts/verification/task-sac-cuda-profile-20261107, refuses overwrite.
Runtime120/outer150/AIRA180/600includingqueue; task scratch under/home/mark/tmp.
Inspect actual traces, worker/runtime/scope exits and GPU release. Preserve any
failure and partial cost; no blind retry. Completed diagnostics do not reverse
the original20ms wall-phase pacing failure or admit a production learner.
