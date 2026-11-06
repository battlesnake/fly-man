# Current — 6 November 07:39 Europe/Tallinn

Check actual Tallinn time, latest messages, pause/hold markers and BOTH host AIRA
running and queued requests. No duplicates or sub-agents. Predictor series STOPPED.
All old fitting, collection, benchmark, qualification and first/second-seed review
alarms are stale. Use current artifacts and ownership below, not alarm-era counts.

## All training and collection complete

ALL 27 fixed fits are complete: graph/MLP/GRU × 16k/160k/1.6M rows × three seeds,
each 16,384 updates and 1,967,150 target frames. Final GRUseed3 finished normally
07:19:52; GPU allocations released and checked again 07:35. Do not launch more
fits. Common fitter remains night-only; no daytime qualification is implied.

Common root: artifacts/repertoire/common-students-20261106. Original 18 endpoints
are verified in all-endpoints-verified.json; larger nine in
large-dose/campaign-complete-verified.json. Large campaign SHA:
a90b7a61f1a5c4efd02c595c94c2de1652b0c0a33b8dcc1c8889b90a67411b5f.
Final GRUseed3 is large-dose/runs/gru-1600000-61106113/training-resume-1,
checkpoint eb2366215b2ab7cc922070f7300461befe61cead04bb1b03a0f88bbea0ed8656.

Collection CLOSED: 1,920,250 admitted rows / 7,927 episodes / 1,989,126 decisions,
zero numerical failures and two audited teacher-chart exclusions. Target met;
8,000 was a maximum. Do not run collect7 or the 73 unused optional entries.
artifacts/teaching/common-sequences-20261106/collection-target-complete.json seals
closure. The balanced nested 1.6M pack is complete; expert states are NOT current-
student DAgger. Uniqueness audit applies only to its earlier 332,250-row prefix.

## Current CPU ownership — refresh before acting

At 07:39:32, two running CPU scopes and one queued; no GPU work:

- Large GRUseed3 batch1: PID1759630/start7350913, watcher08:14:55, active.
  This is the last larger-data model review; inspect current progress/report.
- Original lane1batch13: PID1818514/start7420998, watcher08:23, active.
  Graph16kseed3 started from387/500, then the still-unstarted GRU16kseed3 review.
- Teacher recoveredbatch3: PID1845244/start7454663, watcher08:23, queued.
  Continues from290 verified cases. The fixed500 baseline is incomplete.

Actual inventory: artifacts/runtime/common-current-ownership-20261106-0740.json.
Scope/console names and manifests remain under artifacts/runtime. Generic watchers
verify actual host PID/startticks; absolute shutdown08:25. Queue waiting is not
completion. Do not steal priority or change unrelated jobs.

Original lane0batch12 is COMPLETE, including last17 MLP16kseed3 cases. All500
case hashes and normal worker/systemd exit verified; physical-batches/lane0-batch12/
verified.json. Do not launch lane0batch13. Original lane1batch12 ordinary387-case
deadline also verified before current continuation. No physical case repeated.

Larger graphseed3 batch2 and MLPseed3 batch1 are COMPLETE500 each. All files,
endpoint/source hashes and normal exits verified. Calm means4.5402s and3.5190s;
zero survivors/invalids. Receipts completed-verified.json in their runtime review
directories. Do not continue those models. Third-seed gallery waits for GRU.

The03:46 alarm is stale; artifacts/runtime/stale-first-comparison-alarm-0346-20261106.json
verifies its already-complete first-seed v2 gallery and all pipeline hashes.

## Finish identical physical comparisons

There are24 COMPLETE model reports /12,000 cases, zero30s survivors and zero
numerical invalids: sixteen original-dose reports plus eight larger-dose reports.
Original graph/GRU16kseed3 and larger GRU1.6Mseed3 remain incomplete. Same500 cases/model,100 per calm/
wind/lateral/back/mixed,30s with full1.5s fall tails; ten source families40–49.
Never treat correlated cases as independent source families. All are development,
not final tests. No promotion, robust walking/recovery or wiring advantage claim.

Read ops/common-student-physical-review-20261106.md and
ops/common-review-report-repair-20261106.md. Recorder qualification is COMPLETE:
190 engineering decisions, five statistics/schedule tests, all routing checks.
Do not repeat. Case SHA7130b5a2c733b2150ab774b78c907efd9be898dc6b5fe798ed3647d70cf07e5b.
Always run prepare_common_review_output before the unchanged reviewer. Completed
shards are verified/skipped. Failed/interrupted/changed shards need explicit audit,
never deletion/recollection or a fabricated normal deadline.

For verified normal original-lane deadlines:
`.venv/bin/python -m scripts.start_common_physical_lane --lane L --batch N`.
This keeps disjoint lane ownership and attaches its bounded generic watcher.
For verified normal larger-review deadlines:
`artifacts/runtime/start-common-large-physical-20261106.py --run RUN --batch N`.
It routes the unchanged reviewer through the explicit large campaign. Before any
continuation verify result/segment/source/case hashes, worker and systemd normal
exit; save the verified receipt. All current runs have fixed completed endpoints.

## Completed comparisons and replays — do not repeat

All three160k training seeds have complete physical trios. Calm means:
graph4.0236/5.4256/5.2756s, MLP3.5518/3.3862/3.8782s, GRU1.9136/2.0962/2.1768s.
comparisons/160k-three-seed-summary.json is descriptive, not pooled significance.
Null graphs are still needed to attribute any difference to anatomical wiring.
All three graph seeds also have complete1.6M reviews: calm4.4068/5.2032/4.5402s.
Descriptive graph-three-seed-dose-summary.json under large-dose/comparisons records
160k→1.6M changes+0.3832/−0.2224/−0.7354s, no pooled uncertainty/significance test.

All15-clip galleries below passed software ordinary/final-frame checks and selected
visual inspection, with pipeline-complete.json; preserve recorded startup failures:

- comparisons/160000-61106111-v2 and16000-61106111
- comparisons/160000-61106112 and16000-61106112
- comparisons/160000-61106113
- large-dose/comparisons/1600000-61106111 and1600000-61106112

Second-seed larger gallery completed normally25.290s/634,604KiB, no browser failure.
Matched calm026 selected graph/MLP/GRU falls14.52/5.08/3.94s; graph mean5.2032s,
so long selected tail is not representative or success. Force/grid/mechanics
images inspected; no toe-causality or recovery claim.

Saved dose contrasts and plots are COMPLETE/inspected for first two seeds:
comparisons/data-dose-61106111 and61106112 (16k→160k), and
large-dose/comparisons/data-dose-61106111 and61106112 (160k→1.6M).
The smaller contrast's graph calm changes−0.7894s then+1.4816s; larger contrast
+0.3832s then−0.2224s. Latest larger second-seed interval[−0.990920,+0.536735],
graph disturbed differences+0.0070–0.0770s all span zero; GRU worsens. Same update/
target exposure, one seed per report, ten source clusters, pointwise intervals,
no multiplicity correction or convergence claim. Larger expert coverage has not
solved walking. Latest analysis7.064s/764,316KiB, no physics/inference/optimizer.

At complete third-seed trios, use saved-data builders/contrasts, inspect actual
plots and software full-fall replays. No new physics for plots. Keep seed effects
separate and preserve failures. Remaining required work is third-seed16k/1.6M
physical completion, galleries and paired dose contrasts plus teacher baseline.

## Excluded GPU interruption and fresh replacement routing

Read ops/common-supervision-interruption-20261106.md. Original large graphseed2
failed06:26:54 after nvidia-smi3s timeout; supervision_error,child−15,wrapper124.
Original9,472 checkpoint/9,600 logged actor remains EXCLUDED. No resume/evaluation.
Artifact audit and three routing tests COMPLETE; do not repeat or infer timeout
cause from memory accounting. Exactly ONE fresh replacement initialized at zero,
completed16,384 updates; no failed/engineering checkpoint reused.

Only valid graph1.6Mseed2 path:
large-dose/fresh-retry-1/runs/graph-1600000-61106112/training,
SHAb69fd69e9a628665c6310528810a58884a6d36da1bc687e7643a588771b803f7.
Its500-case physical review, gallery and dose contrast are COMPLETE. Receipt
large-dose/fresh-retry-1/receipt.json validates routing/preserved failed files.
Never let a generic old resolver select the failed original tree. Read-only wrappers
artifacts/runtime/compare-common-large-seed2-20261106.py and
build-common-large-seed2-gallery-20261106.py already completed their work.

## Privileged teacher baseline still in progress

Read ops/common-teacher-baseline-20261106.md and
ops/common-teacher-output-repair-20261106.md. Recorder qualification COMPLETE
(three tests/24 engineering decisions); no repeat. Original58 cases were saved
before a missing summary directory caused output failure. Audit preserved the
failure and all bytes, linked identical case files into
artifacts/review/common-teacher-20261106-recovered-1, and added segments directory.
No repeated physics, fake deadline or changed recorder. Recoveredbatch2 ended
normally290/500,253,530 decisions/253,526 teacher calls,two teacher-chart adverse
cases,zero numerical invalids. All290 file hashes and normal worker/systemd exits
verified; batch2-review/verified.json saved. Scope1129.930s/1,624,088KiB.

Current recoveredbatch3 skips those290 cases. At normal deadlines verify/save
receipts then use artifacts/runtime/start-common-teacher-recovered-review-20261106.py
--batch N. It calls scripts.continue_common_teacher_review with repair receipt.
Do not use original launcher. Reference access is privileged; none of these
baseline rows may become fitting data. At500 inspect all outcomes/full falls.

## Next method work and limits

Wiring-control preparation/six fixture tests COMPLETE; read
ops/wiring-control-preparation-20261106.md. Full15,091,983-edge null construction,
real-graph cost/interface/optimizer qualification and prospective multiple null
seeds remain unrun. No null actor production. Signed-degree swaps preserve
incoming weights but not outgoing weighted strength; fixed original I/O must not
be reselected to conceal disconnection. No mixing guarantee from swap count.
Encoder-only/recurrent graph and pooled current-student DAgger remain future work.
Do not launch another learner while completing this comparison from stale alarms.

Both retained motor pins verify; unopened final tests remain unchanged. Main
learned muscle commands pass through fly graph; MLP/GRU are diagnostic controls.
Use bounded AIRA and scratch under/home/mark/tmp, no paid compute, priority changes
or unrelated-job stopping. Night stop launches08:15/jobs08:25/report08:30. Qualified
separate daytime GPU requires synchronized5ms work/10ms pauses and<10GB aggregate;
night cap8GB. Later pauses override. Record actual evidence, costs and ownership.
