# Batch the already declared matched endpoints

The first graph fit admitted at02:48:23 after a long shared-memory queue. Its
actual fitting speed is substantially faster than the tiny qualification estimate.
Avoid repeating a queue/watcher/launcher cycle for each of the remaining17 fits.

This changes scheduling only. The immutable campaign still defines exactly18
fresh16384-update endpoints, data, sources, seeds, loss, optimizer and order.
scripts.run_common_student_batch invokes the unchanged qualified training CLI
sequentially in fresh subprocesses under ONE bounded GPU supervisor/AIRA scope.
There is never more than one learner. Completed endpoints are checksum-verified
and skipped. Only a verified ordinary-deadline segment may resume the same run
with its exact optimizer/RNG checkpoint. Any failed/signalled/missing-result
segment stops scheduling; no intermediate selection or silent retry.

Use this only after the existing standalone graph scope exits normally; inspect
both scopes and queued requests. Parent wrapper is CPU-only, CUDA remains in the
existing child CLI. Runtime supplies unpaced-night environment and whole-device
7GB watchdog/8GB cap. Child processes inherit its process-group/cgroup cleanup.
No shell or detached children. Each child is bounded by remaining batch time;
reserve60s for checkpoint/exit. Stop before08:15 for new endpoints, all work
before08:25. Ordinary child deadlines end the batch; next bounded batch continues
that same endpoint. One generic exact-host completion watcher reviews each batch.

Host6GiB/VRAM4GiB reservation, runtime1500/outer1530/AIRA1560s, batch1440s. Same
3GB child allocator. No daytime path is qualified. An orchestration-only unit
check must cover completed/ordinary-deadline/failed/missing-result handling
before use. No repeated optimizer qualification, altered source hashes or
engineering weights. Record actual batch and individual-run costs separately;
shorter scheduling latency is not improved controller performance.
