# Current — 6 November 05:53 Europe/Tallinn

Check actual time, latest user messages, pause/hold markers and BOTH host AIRA
running/queued jobs. No duplicate continuations or sub-agents. Predictor series
STOPPED. Old pilot, preparation, CUDA qualification, fitting and first-seed
viewer/analysis alarms are stale; do not repeat their work.

## Current owned jobs

- GPU large-dose batch1: human-fly-common-large-students-batch1-20261106,
  PID697267/start6708270; ACTIVE since05:39:17. Runtime733751/start6735067,
  artifacts/runtime/20261106T053917-733751.jsonl. First graph seed61106111
  COMPLETE16,384 updates, checkpoint639be20c…; now fittingMLP1.6M seed1.
  No completed large physical result yet.
  Console common-large-students-batch1-20261106-console.log, receipts same stem
  ending-review. Watcher06:27:49, service06:29:49. Do not duplicate.
- Original physical lane0batch7: PID809147/start6792228, ACTIVE05:53;
  watcher06:41:49. Continues MLP16k seed2 from255/500 and later lane entries.
  Batch6 normal exit/source/segment hashes verified.
- Original physical lane1batch7: PID753904/start6752826, ACTIVE05:53;
  watcher06:35:15. Continues graph16k seed2 from225/500. Batch6 normal exit,
  source/segment hashes and costs verified in physical-batches/lane1-batch6/verified.json.

- NEW large graph physical review: human-fly-common-large-physical-graph-1600000-
  61106111-batch1,PID840760/start6812615,queued05:52. Watcher06:45:12,
  service06:47:12. Console/receipts in artifacts/runtime with matching stem.
  Output large-dose/runs/graph-1600000-61106111/development. CPU3GiB,
  CUDA hidden,1200/1230/1260/1290s review/worker/outer/AIRA.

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
the ORIGINAL18; do not overlap their ownership. The first graph physical review is now queued (above). Fixed update exposure is not convergence, full data coverage
or guaranteed skill. Both retained pins/finals remain unchanged.

For a normal deadline in the LARGE graph physical review, verify worker/systemd
exit, latest saved segment/source/case identities, and write receipt/verified.json
with passed:true. Continue only that same reviewed endpoint using
`.venv/bin/python artifacts/runtime/start-common-large-physical-20261106.py
--run graph-1600000-61106111 --batch N`. This operational launcher reuses the
qualified explicit-campaign prepare/review routes and generic watcher. It refuses
active duplicates and failed/incomplete endpoint adoption. No new physics from
old complete cases; interrupted shards require audit. Do not use the original
lane launcher for large outputs. At completed matched reviews, use explicit
campaign viewer route and actual software-browser/full-fall inspection.

## Completed results — reuse, do not repeat

All18 original fits COMPLETE: graph/MLP/GRU×16k/160k×3seeds,16,384 updates each.
all-endpoints-verified.json pins their identities. Nine model reviews COMPLETE:
first seed all6, plus all160k seed2. All4,500 trials fall before30s; zero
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
