# Bounded host replay engineering

Declared before execution. Implement a fixed-size NumPy float32 ring for actual
current/next physical inputs, executed138 groups, reward and separate physical
termination/external truncation. The original recorder/actor/SAC sources remain
unchanged. No teacher data admission, native integration, inference or optimizer.

Require finite actual next inputs, identical sampled/executed groups, exact
float32 continuity within an episode, sequential episode/tick identities and no
post-boundary tails. Check all fields before mutation. Physical termination
disables bootstrap; external truncation keeps it. Host array budget is checked
before allocation. This budget excludes Python/checkpoint temporary overhead;
actual process peak must be measured. Snapshot streams uncompressed arrays with
source/data hashes and exact PCG64 sampling state. Restore requires the caller's
external metadata hash; refuse overwrite, partial files and changed data/method.
Operational normal-deadline/failed-run admission belongs to the future runner.

Four new tests cover budget refusal, atomic bad-row/boundary refusal, ring wrap
and batch copy isolation, exact disk/RNG/continuation plus corruption refusal.
Then use ONLY the52 existing original engineering recorder rows, not duplicate
restores or tails. Capacity40 forces12 overwrites across three episodes. Save
mid-third-episode at row30, compare eight16-row sample batches after restoration,
then append the remaining22 rows to both rings and compare all fields and draws.
These are engineering rows, EXCLUDED from production, with zero new physics.

Root artifacts/verification/task-host-replay-20261107, no overwrite. CPU1GiB,
oneBLASthread,CUDAhidden,90worker/120AIRA/600queue+execution. Scratch under
/home/mark/tmp/human-fly/task-host-replay-20261107. Inspect source/data hashes,
test report and normal scope exit. No production memory claim from this small
ring; report exact array-byte scaling and checkpoint overhead separately.
Keep pins/finals and all closed campaigns unchanged.
