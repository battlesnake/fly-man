# Schedule the existing physical comparison in two CPU lanes

This changes scheduling only. The campaign, endpoints, cases, recorder, physical
criteria and source hashes remain unchanged. The initial three 160k seed1 reviews
must be complete before this scheduler starts. No actor update or new physics
method is introduced. Each lane is one sequential process chain; lane 0/1 takes
the even/odd indices of the immutable campaign order, so they never own the same
run. A lane lock prevents duplicate batches in that lane. Existing standalone
review jobs must have exited before launching the lanes.

Run only fully completed training endpoints; record pending fits and leave them
for a later batch. Never inspect or evaluate intermediate actors. Completed
reviews are skipped after endpoint/identity checks. Incomplete reviews use the
existing preparation helper then the unchanged native reviewer, which verifies
and skips every completed case. Failed or changed shards retain the existing
refusal; no deletion, implicit repair or repeated physics. A normal physical
segment deadline may continue the same review in a later bounded batch.

Each lane: CPU 3 GiB, one Torch/BLAS thread, no CUDA, batch at most 1440 seconds,
outer 1530 / AIRA 1560 seconds. A reviewer segment is at most 600 seconds with its
existing 90-second admission margin. The wrapper checks the actual night window,
pause markers and remaining absolute shutdown time before every segment. At
08:15 it stops starting segments; all work ends before 08:25. Each actual AIRA
supervisor receives the existing bounded generic completion watcher. No global
GPU runtime lock is used by CPU review. This reuses the measured three concurrent
3 GiB native reviews; it does not claim a new parallel throughput benchmark.

At complete paired groups, build the saved comparison viewer/plots with the
existing builder, keeping data dose and training seed separate. All 18 reviews
remain required for the declared comparison, regardless of early failures.
