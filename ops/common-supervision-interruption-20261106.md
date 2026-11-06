# Common GPU supervision interruption — one fresh attempt

At06:26:54 the selective nvidia-smi memory query exceeded its unchanged3s timeout.
Runtime20261106T061503-988126.jsonl stopped the owned process group, recording
supervision_error/returncode−15; wrapper exit124. AIRA printed normal termination,
but that does NOT make this a normal learner deadline. The incomplete graph1.6M
seed61106112 failed with Training signal15. Last logged update9,600; its last
atomic checkpoint/counters and every failure/source byte are preserved. No
physical evaluation, resume or weight selection from this attempt is permitted.
The completed first-seed graph/MLP/GRU fits and their reviews remain intact.

At06:28 host telemetry responded in51ms; no compute allocations remained. Preserve
the receipt common-large-batch2-supervision-stop-20261106.json. Host memory had
reached6GiB with zeroOOM/kill in the earlier snapshot. That is evidence of pressure,
not a proved cause of the query timeout. Do not lengthen/ignore watchdog failures.

Declare ONE fresh operational attempt at the SAME graph1.6M seed61106112 endpoint:
unchanged original campaign, initialization seed, inputs/data, normalization,
optimizer, RNG/window exposure and16,384 updates. It starts from update0 with no
--resume. No failed/engineering tensor is loaded. Output goes under
large-dose/fresh-retry-1/runs/<run>/training; original failed bytes stay in place.
Charge all discarded earlier updates/exposures/time separately. This is a fixed
interruption replacement declared before any physical score, not model selection.
If this fresh attempt fails, there is no automatic second fresh attempt.

The new routing wrapper changes only next-segment location for this one run;
the unchanged batch runner and qualified learner remain the implementations.
Other completed runs are skipped and remaining unstarted runs follow the original
campaign order. Ordinary deadlines in the fresh attempt may resume ONLY its own
verified optimizer/RNG checkpoint; failed/signalled/missing results still refuse.
The old batch launcher deliberately remains blocked by the original failure.
Only the receipt-bound operational launcher may use this exception. No fictitious
normal result, relocation of failed evidence or modification of sealed sources.

Before launch: three routing/refusal tests and an artifact-only checkpoint audit
must pass. Inspect actual checkpoint counters, finite state/provenance, hashes,
runtime/child failure and current GPU release. No optimizer or inference is run
for the audit; the checkpoint stays excluded regardless of its finite values.
Do not repeat CUDA learning qualification: no model or optimizer math changed.
Seal the new routing/test/spec/audit sources in the operational retry receipt.

Use8GiB host reserve/cap instead of6GiB to leave more host-cache room; this does
not establish the timeout's cause or guarantee a fix. VRAM reservation4GiB,
allocator3GB,whole-device7GB watchdog/8GB cap remain unchanged. --gpu UNPACED,
1440/1500/1530/1560s learner/runtime/outer/AIRA,absolute bounded queue/service and
generic exact-PID watcher; no priority changes. Reject late admission. Stop new
experiments08:15,jobs08:25,report08:30. This method remains night-only.
Fresh completed endpoints require the same500-case30s reviewer and explicit
campaign identity. Preserve both retained pins and unopened final tests.
