# Current — 6 November 07:27 Europe/Tallinn

Check actual time, latest messages, pause/hold markers and BOTH host AIRA running
and queued jobs. No duplicates/sub-agents. Predictor series STOPPED. Old03:19/03:31/03:33/03:34/03:38
batch1/review2 and all old qualification/collection/first-seed alarms are stale.

## Fixed training and collection COMPLETE

ALL27 declared fits complete:18 original16k/160k plus9 large1.6M,each16,384updates/
1,967,150targetframes. FinalGRUseed3 normal continuation completed07:19:52;
checkpointeb236621… under large-dose/runs/gru-1600000-61106113/training-resume-1.
large-dose/campaign-complete-verified.json and fresh-retry-1/batches/batch2/verified.json
save actual endpoint/source/pin/runtime checks. GPU scope/queue empty and no
compute allocations at verification; do NOT launch more fits from stale alarms.
Original interrupted graphseed2 remains EXCLUDED; one fresh replacement complete.
Collection CLOSED,balanced1.6M pack complete; do not run collect7 or remaining73
optional schedule cases. Receipt collection-target-complete.json explains maximum.

## Current CPU ownership

- Original lane0batch11 PID1730427/start7311910 and lane1batch12 PID1711902/
  start7294155 ACTIVE. Same remaining16k seed3 cases,skip verified completed shards.
- LargeMLPseed3 reviewPID1675359/start7252990 ACTIVE,watcher07:58:36.
- LargeGRUseed3 reviewPID1759630/start7350913 QUEUED,watcher08:14:55.
- Largegraphseed3 batch1 NORMAL404/500,all case hashes verified. Batch2PID1764429/
  start7357620 QUEUED,watcher08:16:02; only96remainingcases.
- Teacher recoveredbatch2 PID1681550/start7257044 ACTIVE,watcher07:59:17.
  Same500-case privileged baseline; started from144savedcases,onechartfailure.
- Second-seed1.6M saved comparisonPID1777257/start7378569 and galleryPID1777284/
  start7378587 QUEUED,watchers07:41:52,absolute900s includingqueue. Output
  large-dose/comparisons/data-dose-61106112 and1600000-61106112. Inspect actual
  results/plots/browser/falls, preserve failures; no completion claimed yet.
  Existing wrappers validate fresh-retry receipt and route only freshgraphseed2,
  never originalfailedtree. No learning/inference/newphysics; sameanalysis math.

All job names/consoles/receipts under artifacts/runtime; inspect BOTH AIRA sections
before action. Actual07:23:48 snapshot common-current-ownership-20261106-0724.json
predates freshgraphseed2 completion and new saved-data jobs. Genericwatchers and
absolute night bounds apply; no queuepriority changes.

## Newly completed reviews and galleries

Freshgraph1.6Mseed2 COMPLETE500; finalbatch279.162s/1,639,524KiB,all case files and
normal exits verified. Calmmean5.2032s,zero survivors/invalids. Together withMLP/GRU
this completes the matched second-seed1.6M physical trio. There are21complete model
reports/10,500cases,zero30s survivors/invalids; fifteenoriginal plus sixlarge.
Third-seed160k gallery COMPLETE/pipeline-complete.json,all15 ordinary/finalframes,
actualSwiftShader,plots/selectedfullfalls visually inspected. Scope26s/1,021,568KiB.
No startupfailure/retry. Allfirst/secondseedoldgalleries also complete; don'trepeat.

Second-seed16k→160k comparison COMPLETE and visually inspected:
comparisons/data-dose-61106112,inspection-complete.json. Graphcalm+1.4816s,
MLP+0.3630,GRU+0.3612; graphCOM velocityerror worsens slightly. Firstseedgraphcalm
contrastnegative. One seedperreport,pointwiseclusters,notgeneraldata-dose/recovery.
Scope8.210s,peakaccounting1GiB/capreached,noheadroomclaim.

## All three 160k seeds — descriptive summary complete

comparisons/160k-three-seed-summary.json:9 complete model reports/4,500 cases;
calm means range graph4.02–5.43s,MLP3.39–3.88s,GRU1.91–2.18s. No30s survivor.
No new pooled interval, model inference or physics. This GRU configuration did
not fix walking; null graphs still required for any wiring attribution.

## Completed saved-result contrast

large-dose/comparisons/data-dose-61106111 COMPLETE, plot visually inspected.
One seed,160k→1.6M, identical updates/exposure/norm and500paired cases/model:
graph mean survival+0.3832s calm,+0.17–0.25s disturbed; MLP mostlynegative,
GRUnearzero. Pointwise source-cluster intervals, tenfamilies, no multiplicity
correction or training-seed pooling. No30ssurvival/recovery/convergence claim.
No physics/inference/optimizer. Second-seed analysis now uses an explicit receipt-checked wrapper for the fresh
replacement; never use failed-original graphseed2.
All21 complete model reports cover10,500cases,zero survivors/invalids; fifteen
original-dose models plus six larger-dose models. Remaining reports incomplete.

## GPU supervision failure and ONE fresh attempt

Read ops/common-supervision-interruption-20261106.md. Original large batch2
FAILED at06:26:54 when nvidia-smi hit its3s timeout: supervision_error,child−15,
worker/systemd124. Original graph seed61106112 has failure.json, last logged9,600
updates; atomic checkpoint9,472. It is EXCLUDED from resume/evaluation. Preserve
all bytes. Do not invent a deadline or use the original blocked GPU launcher.

Artifact audit and three routing/refusal tests PASSED, no optimizer/physics;
artifacts/verification/common-supervision-20261106/report.json. All engineering
checks are complete; do not repeat. Receipt large-dose/fresh-retry-1/receipt.json
seals old files, new routing and exactly one fresh attempt. Fresh original seed/
initialization started at0 with no --resume and COMPLETED16,384 updates in180.107s,
1,967,150 frames, checkpointb69fd69e9a628665c6310528810a58884a6d36da1bc687e7643a588771b803f7.
Endpoint receipt fresh-retry-1/graph-seed2-endpoint-verified.json. The new wrapper
only routes this run's output; all other runs follow original campaign order.

Same campaign SHAa90b7a61f1a5c4efd02c595c94c2de1652b0c0a33b8dcc1c8889b90a67411b5f,
nine1.6M fits; all math/data/seeds/exposure unchanged. Historical continuation command (all fits now COMPLETE; do not invoke):
artifacts/runtime/start-common-fresh-gpu-20261106.py --campaign
artifacts/repertoire/common-students-20261106/large-dose/campaign.json --batch N.
Only normal worker/runtime/child exits permit continuation, after saving
fresh-retry-1/batches/batchN/verified.json. Failed/missing/signalled results refuse.
No second automatic fresh attempt. Source transforms and prelaunch receipt saved.

--gpu UNPACED;3GB allocator,7GB whole-device watchdog/8GB cap,4GiB VRAM reserve.
Host8GiB cap/reserve,1440/1500/1530/1560s bounds and absolute service deadline.
Measured VRAM1.3254GB. Host accounting reached cap; file-cache dominated snapshot,
zeroOOM/kill, no headroom claim or proven timeout cause. Runtime guard unchanged.
This fitter remains NIGHT ONLY. Stop launches08:15/jobs08:25/report08:30.

## Large physical comparisons

First-seed graph/MLP/GRU reviews COMPLETE:500 each, zero30s survivors/invalids.
Calm means4.4068/3.4270/1.9464s, versus4.0236/3.5518/1.9136 at160k. Fixed update
exposure and expert coverage alone have not solved walking. No promotion or
recovery claim. All first-seed review scope exits/identities verify; do not rerun.
Large gallery is COMPLETE and inspected; first browser startup failure preserved.
Remaining large endpoints still require identical
500 cases, full falls, source-cluster uncertainty and comparisons across seeds.

For ordinary large-run physical continuations use
artifacts/runtime/start-common-large-physical-20261106.py --run <run> --batch N,
after source/worker/systemd/segment verification and receipt/verified.json. For
ONLY replacement graph61106112 use start-common-fresh-physical-20261106.py.
Both route the unchanged reviewer via common_campaign_entry with explicit large
campaign; the original18 review lanes do not own large endpoints. No intermediates.

## Teacher output repair — original failure preserved

Read ops/common-teacher-baseline-20261106.md AND ops/common-teacher-output-repair-
20261106.md. Original recorder qualification is COMPLETE/PASSED (3 tests/24
engineering decisions); do not repeat. Production saved58 cases/84,897 decisions,
then failed writing its segment because the directory did not exist. No physics
failure is inferred from this output error; adverse cases remain preserved.

Artifact-only audit PASSED at artifacts/verification/common-teacher-output-repair-
20261106/report.json. It verified all58 case/file/identity hashes, preserved original
failure and created identical immutable links in artifacts/review/common-teacher-
20261106-recovered-1 plus segments directory. No fake original deadline result.
The qualified recorder is unchanged. Wrapper scripts.continue_common_teacher_review
verifies receipt then routes original reviewer; existing case hashes skip58.

Use artifacts/runtime/start-common-teacher-recovered-review-20261106.py --batch N
for verified normal later deadlines, never original launcher. Recoveredbatch1 ended normally at144/500 and is verified. Current recovered
batch2 has its exact-process watcher. CPU3GiB,1200/1230/1260/1290s,CUDA hidden,
absolute shutdown and late-admission checks. At500 complete inspect condition
outcomes/teacher-chart failures/numerical invalids and full-fall replays. Reference
access remains privileged and NONE of these rows are fitting labels.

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
all-endpoints-verified.json pins their identities. Sixteen model reviews COMPLETE (13 original and3 large-dose):8,000 trials, zero30s survivors and zero numerical invalids. First two seeds are complete at16k/160k; third-seed graph160k is now also complete. Seed2 graph/MLP/GRU calm means5.4256/3.3862/2.0962s. Remaining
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

Second-seed16k gallery COMPLETE/visually accepted: comparisons/16000-61106112.
All15 software ordinary/final checks pass; inspected plots/three calm tails/mixed
force frame. Scope72.129s/1,049,484KiB. Do not repeat this completed gallery.
