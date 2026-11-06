# Current — 6 November 07:19 Europe/Tallinn

Check actual time, latest messages, pause/hold markers and BOTH host AIRA running
and queued jobs. No duplicates/sub-agents. Predictor series STOPPED. Old03:19/03:31/03:33/03:34
batch1/review2 and all old qualification/collection/first-seed alarms are stale.

## Actual current ownership — checked07:18:01

- GPU freshbatch1 COMPLETED normally07:03:13, five new complete endpoints;
  finalGRUseed61106113 stopped normally16,063/16,384. Eight of nine complete.
  batch1/verified.json saved. SAME321updates QUEUED in freshbatch2,
  PID1674271/start7252238,watcher07:58:28/service08:00:28. No duplicate fit.
  Console common-fresh-students-batch2-20261106-console.log; output
  large-dose/fresh-retry-1/batches/batch2. Check actual worker/runtime/result.
- Original lane0batch10 NORMAL: MLP16kseed3 at217,all saved hashes verified.
  Lane0batch11 PID1730427/start7311910 QUEUED. Lane1batch11 ended
  normally at169 graph16k seed3; ALL saved hashes verified. Lane1batch12
  PID1711902/start7294155 QUEUED. Previous normal batches verified. Third-seed
  160k trio COMPLETE; remaining16k seed3 cases owned by these lanes. Same
  scripts.start_common_physical_lane; never repeat saved cases.
- Large freshgraphseed2 batch1 NORMAL379/500,ALL case hashes verified. Batch2
  PID1711638/start7293909 QUEUED,watcher08:05:25; skips379. Use
  start-common-fresh-physical-20261106.py ONLY for this replacement tree.
- LargeMLP/GRUseed2 COMPLETE500 each,zero survivors/invalids,all case files
  verified and normal exits. Their completed-verified.json receipts saved. Do not
  rerun; matched gallery awaits freshgraphseed2. Largegraphseed3 PID1605440/
  start7223499 ACTIVE,watcher07:53:41.
- LargeMLPseed3 PID1675359/start7252990 QUEUED,watcher07:58:36. Complete endpoint
  253cf20a… has16,384updates/1,967,150frames. GRUseed3 is INCOMPLETE: no physical
  review until its remaining321 updates and normal parent exit are verified.
- Recovered teacherbatch1 normal144/500, onechartfailure/zero numericalinvalids,
  receipt verified. Recoveredbatch2 PID1681550/start7257044 QUEUED,watcher07:59:17,
  skips all144. Use start-common-teacher-recovered-review-20261106.py only.

Actual snapshot artifacts/runtime/common-current-ownership-20261106-0719.json:
oneCPU scope and sevenqueuedjobs. Check actual status before action. FinalGPU321
updates still awaiting memory admission; no priority changes/resubmission.
Third-seed160k gallery common-160k-seed3-gallery-20261106 PID1699882/start7279859
is still QUEUED,CPU3GiB/absolute900s,watcher07:25:25. Output
comparisons/160000-61106113; inspect actual browser reports/fullfalls. If queue
expires, preserve evidence and check whether any output exists before a retry.

Second-seed16k→160k comparison COMPLETE and visually inspected; do not repeat.
comparisons/data-dose-61106112,inspection-complete.json. Graph calm+1.4816s
(pointwise source interval0.408835–2.519430),MLP+0.3630,GRU+0.3612s. Graph COM
velocity error worsens slightly; longer survival is not recovery. First-seed graph
calm difference was negative. No pooled data-dose conclusion; no newphysics.
Scope8.210s,peak accounting1GiB/cap reached,no headroom claim.

Large FIRST-seed gallery and paired data analysis COMPLETE,
including one successful unchanged browser-only retry after preserved startup
failure. Its pipeline-complete.json is saved; do not repeat from stale alarms.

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
No physics/inference/optimizer. Utility scripts.compare_common_campaigns needs
explicit audited fresh-retry routing before using failed-original graphseed2.
All20 complete model reports cover10,000cases,zero survivors/invalids; fifteen
original-dose models plus five larger-dose models. Remaining reports incomplete.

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
nine1.6M fits; all math/data/seeds/exposure unchanged. Current continuation command:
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
