# Current — 6 November 06:22 Europe/Tallinn

Check actual time, latest user messages, pause/hold markers and BOTH host AIRA
running/queued jobs. No duplicate continuations or sub-agents. Predictor series
STOPPED. Old pilot, preparation, CUDA qualification, fitting and first-seed
viewer/analysis alarms are stale; do not repeat their work.

## Current owned jobs

- GPU large-dose batch2: human-fly-common-large-students-batch2-20261106,
  PID905498/start6888019, ACTIVE since06:15:03, runtime988126, UNPACED.
  GRU1.6M seed61106111 COMPLETED16,384updates/1,967,150frames at06:21:43;
  parent confirmed normal child exit. Checkpoint59d8220c619a0a47841afa26edf382e56543c9e0fb52fbeb8dd0cf85f493ab8a.
  Receipt large-dose/gru-seed1-endpoint-verified.json. Batch now trains FRESH
  graph1.6M seed61106112 in declared order. Enclosing batch still active;
  do not infer normal batch exit from its completed child. Watcher06:57:46.
  batch2-launch-verified.json records unpaced resume, VRAM937,426,944B so far
  and host6GiB cap reached withzeroOOM/kill at snapshot. Current telemetry may
  be higher;7GB watchdog/8GB cap remains. Do not duplicate or select intermediates.
- Original physical lane0batch8: PID954538/start6924880, ACTIVE06:22;
  watcher07:03:55. Resumes graph160k seed3 from182/500. Batch7 normal exit,
  worker/source/segment hashes verified in physical-batches/lane0-batch7/verified.json.
- Original physical lane1batch9: PID1064951/start6976568,QUEUED06:20;
  resumes GRU16k seed2 from355/500, then remaining declared lane entries.
  Watcher2026-11-06T07:12:32.496067+02:00. Batch8 normal worker/systemd/source/segment
  verification is saved in physical-batches/lane1-batch8/verified.json.

- Larger graph physical review batch2: human-fly-common-large-physical-graph-
  1600000-61106111-batch2,PID1113699/start6988909,QUEUED06:22;
  watcher07:14:35,service07:16:35. Batch1 ended normally at429/500,
  verified in its runtime receipt/verified.json. Continue only71 remaining cases.
  Output large-dose/runs/graph-1600000-61106111/development. CPU3GiB,
  CUDA hidden,1200/1230/1260/1290s review/worker/outer/AIRA.

- Larger GRU physical review batch1: human-fly-common-large-physical-gru-
  1600000-61106111-batch1,PID1120893/start6991593,QUEUED06:22;
  watcher07:15:02,service07:17:02. Completed fixed training-resume-1 only,
  same500 cases and bounds; no intermediate selection or performance result yet.

- Large MLP physical review: human-fly-common-large-physical-mlp-1600000-
  61106111-batch1,PID905929/start6888363,ACTIVE06:16 (14/500). Watcher06:57:50;
  same3GiB CPU/1200/1230/1260/1290s bounds. Completed fixed endpoint only.

Inspect BOTH AIRA sections and actual result/failure, worker-result and runtime/
systemd exit. Queued is not running. Original review continuations use
scripts.start_common_physical_lane --lane N --batch K only after verified normal
prior exit; never overlap a lane or recollect completed cases. Each3GiB CPU,
1440/1530/1560s, bounded service and generic exact-PID watcher.

## Collection and balanced pack COMPLETE

Collection CLOSED at its normal segment6 boundary:7,927 episodes,1,920,250
admitted rows,1,989,126 decisions;zero numerical failures,same2 audited chart
exclusions. Original specification targets1.6M with UP TO8,000 episodes; older
handoff calling8,000 mandatory was wrong.73 schedule entries remain unused.
Preserve collect.json complete:false (maximum schedule not exhausted) and
collection-target-complete.json (target reached). No collection7, repeated
uniqueness audit, pack/declaration or new failure audit is required.

Balanced pack: common-students-20261106/data/rows-1600000/report.json,
SHA7e06cc7c60985c5b39b9c5d14169475d2934ce1930c82a5c4c3de090ca52e5eb.
6,400 episodes,1,600/stratum; nested16k/160k, fixed norm. Scope157.281s reached
4GiB cap; collection6 scope1530.512s reached11GiB cap. Normal exits verified,
no memory-headroom claim. These are teacher states, NOT current-student DAgger.
The old1,367-episode uniqueness audit is complete and applies only to that prefix.

## Active larger-data GPU campaign

Read ops/common-large-student-campaign-20261106.md. Campaign is
artifacts/repertoire/common-students-20261106/large-dose/campaign.json,
SHAa90b7a61f1a5c4efd02c595c94c2de1652b0c0a33b8dcc1c8889b90a67411b5f.
Nine fresh graph/MLP/GRU × seeds61106111/12/13 fits,16,384 updates each, same
qualified inputs/norm/optimizer/window exposure. Original18 JSON unchanged.
Completed prelaunch checks: large-dose/prelaunch-verification.json. Actual GPU
admission/telemetry: large-dose/batch1-launch-verified.json. Do not rerun old
CUDA/routing/launcher qualification or use engineering/rejected weights.

GPU runtime is --gpu UNPACED,3GB allocator,7GB whole-device watchdog/8GB cap;
measured peak1,325,400,064 bytes.6GiB host/4GiB VRAM reservation;1440/1500/1530/
1560s learner/runtime/outer/AIRA. Host cap reached: snapshot1.42GBanon/4.95GBfile,
zeroOOM/kill; no adequate-headroom claim. Active loop only loads minibatches to
CUDA. This fitter is NIGHT ONLY, not daytime-qualified.

At an ordinary batch deadline, verify actual normal worker/runtime exits,
campaign/source/checkpoint identities, then save batches/batchN/verified.json
with passed:true before the next bounded launch:
`.venv/bin/python -m scripts.start_common_gpu_batch --campaign
artifacts/repertoire/common-students-20261106/large-dose/campaign.json --batch N`
No failed/signalled/missing-result model may resume; exact optimizer/RNG and SAME
fixed endpoint only. No intermediate selection. Launcher installs generic watcher.

Completed large endpoints require explicit-campaign routes through
scripts.common_campaign_entry: prepare-review, review, viewer. All500 paired
30s cases/full falls remain required. The original lane launcher only handles
the ORIGINAL18; do not overlap their ownership. MLP review is active; graph continuation andGRU review are queued (above). Fixed update exposure is not convergence, full data coverage
or guaranteed skill. Both retained pins/finals remain unchanged.

For a normal deadline in either LARGE physical review, verify worker/systemd
exit, latest saved segment/source/case identities, and write receipt/verified.json
with passed:true. Continue only that same reviewed endpoint using
`.venv/bin/python artifacts/runtime/start-common-large-physical-20261106.py
--run graph-1600000-61106111 --batch N`. This operational launcher reuses the
qualified explicit-campaign prepare/review routes and generic watcher. It refuses
active duplicates and failed/incomplete endpoint adoption. No new physics from
old complete cases; interrupted shards require audit. Do not use the original
lane launcher for large outputs. At completed matched reviews, use explicit
campaign viewer route and actual software-browser/full-fall inspection.

## Separate privileged-teacher baseline — qualification COMPLETE; review active

Read ops/common-teacher-baseline-20261106.md. The current quaternion teacher has
short qualified controls/bank episodes but no matched30s common baseline. This
new separate recorder uses reference-informed teacher control, not a phase-free
graph actor or fitting data. Same500 opened development cases,30s/full falls;
teacher chart/numerical faults remain adverse. No student gate/source changed.

Qualification COMPLETE: three fault-attribution tests and24 new engineering
decisions (12direct/12recorded,source12/index137), exact actions/qpos/final/count/
force/load parity, diagnostics noninterfering. Report SHA
3a5df9a2c983a8d5859a796d33b86e0cde9b41e09bfe41e78b95fa96752b4af9
at artifacts/verification/common-teacher-review-20261106/report.json. Scope normal,
11.104128s/1,663,772KiB; completion-verified.json pins source/exit evidence.
Do not repeat qualification from its stale watcher. All engineering data excluded.

Production review ACTIVE06:22 (7/500 recorded cases): human-fly-common-teacher-review-batch1-20261106,
PID953906/start6924349,watcher07:03:50,service07:05:50. Console/receipts in
artifacts/runtime/common-teacher-review-batch1-20261106-{console.log,review}.
Output artifacts/review/common-teacher-20261106. CPU3GiB,noCUDA,
1200recorder/1230worker/1260outer/1290AIRA,45s absolute admission margin.
Operational launcher artifacts/runtime/start-common-teacher-review-20261106.py
--batch N reuses qualified scripts.review_common_teacher. It checks source,
qualification, pause, duplicate scopes/queue, and attaches exact-PID watcher.
Actual progress exists at7/500; no full baseline verdict yet. Preserve all cases.

Normal deadline: inspect worker-result, segment/source/case identities and actual
systemd/AIRA normal exit, then save receipt/verified.json with passed:true before
next batch. Failed/incomplete shards require audit, never automatic recollection.
At complete500 inspect100-per-condition outcomes and matched full-fall replays.
Reference access is privileged; do not substitute these scores for students or
admit evaluation rows to fitting. Other jobs retain separate ownership.

## Wiring-control preparation COMPLETE — no production null actor

New isolated utilities and six CPU tests passed: ops/wiring-control-preparation-
20261106.md,human_fly/wiring_controls.py,tests/test_wiring_controls.py.
Report artifacts/verification/wiring-controls-20261106/report.json; source hashes
sealed there. Scope0.240072s/28,648KiB,zero real graphs/optimizer/physics. Degree
control preserves signed degrees and incoming weights but not outgoing weighted
strength; random control changes degrees/sign pattern. Fixed original interfaces
are audited, never reselected to conceal disconnected outputs. A swap count is
not a mixing guarantee. Actual15,091,983-edge cost/structure/actor qualification
and prospective multiple-null seeds are still needed before any null production.
No active campaign or recorder source was edited. Do not repeat fixture tests.
Encoder-only/recurrent-graph and current-student DAgger remain future stages.

## Completed results — reuse, do not repeat

All18 original fits COMPLETE: graph/MLP/GRU×16k/160k×3seeds,16,384 updates each.
all-endpoints-verified.json pins their identities. Eleven model reviews COMPLETE:
first seed all6, all160k seed2 plusMLP/graph16k seed2. All5,500 trials fall before30s; zero
numerical invalids. Seed2 graph/MLP/GRU calm means5.4256/3.3862/2.0962s. Remaining
seeds/doses are still pending; no architecture/wiring advantage or recovery claim.

First-seed 16k→160k paired analysis COMPLETE and plot inspected:
campaign/comparisons/data-dose-61106111. Graph calm difference−.7894s,
pointwise95%CI[−1.5532,−.1138]; disturbed graph CIs include0. MLP/GRU gain
+.12–.35s in disturbed cases. Ten source families, ONE seed, exploratory intervals
without multiplicity adjustment; no general data-dose conclusion or recovery.
No new simulation/inference. Analysis hit512MiB cap despite normal exit; future
comparable analysis needs more reserve. Its generic alarm is stale.

Both first-seed15-clip galleries COMPLETE/visually inspected: comparisons/
160000-61106111-v2 and16000-61106111. All ordinary/final-frame checks, cameras,
playback, force/COM overlays and timeline pass using actual SwiftShader.
Earlier160k browser startup failures remain. The16k outer tool returned143
although completed browser/worker artifacts and normal AIRA log exist; discrepancy
preserved in pipeline-complete.json. Do not rerun either gallery from stale alarms.

Second-seed160k15-clip gallery COMPLETE/visually inspected: comparisons/
160000-61106112. Actual software browser ordinary/final frames, cameras,
playback/mechanics pass; scope75.503s/1,088,188KiB and outer0. Selected calm
graph falls26.92s, not30s success. No repeated physics/gallery from stale alarms.

Both retained motor pins and unopened final tests remain unchanged. Stable task
feedback is the goal; main learned muscle commands pass through the graph and
MLP/GRU remain diagnostic controls. No strong-shove or repertoire claim.

Use AIRA and task scratch, no unrelated jobs/priority stealing/paid compute.
Night stop launches08:15/jobs08:25/report08:30. Common GPU fitter is night-only;
separate qualified daytime work uses synchronized5/10ms and<10GB. Respect later
pauses. Record actual results/costs/artifacts/current ownership in progress.md.
