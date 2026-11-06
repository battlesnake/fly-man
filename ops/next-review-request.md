# Current — 6 November 05:28 Europe/Tallinn

Check actual time, latest user messages, pause/hold markers and BOTH host AIRA
running/queued jobs. No duplicate continuations or sub-agents. Predictor series
STOPPED. Old pilot, preparation, CUDA qualification, fitting and first-seed
viewer/analysis alarms are stale; do not repeat their work.

## Current owned jobs

- Collection6: human-fly-common-bank-collect6-20261106, PID388843/start6474285,
  active. CPU11GiB/four one-thread workers; watcher05:48:49, service05:50:49.
  Receipts artifacts/runtime/common-bank-collect6-review-20261106.
- Physical lane0batch6: PID655743/start6663589, queued; watcher2026-11-06T06:20:22.704726+02:00.
  Continues GRU160k seed2 from343/500. Batch5 ended normally, verified.
- Physical lane1batch6: PID511342/start6575806, active05:26; watcher06:05:44.
  Continues MLP160k seed2 from267/500. Lane1batch5 ended normally and is verified.
- NEW balanced pack/declaration: human-fly-common-large-pack-20261106,
  PID603989/start6635534, queued; watcher06:15:42, service06:17:42.
  Receipts artifacts/runtime/common-large-pack-20261106-review, console
  artifacts/runtime/common-large-pack-20261106-console.log. CPU4GiB,
  children570+60s, outer630/AIRA660; late admission refuses before file creation.

Check actual result/failure, worker-result and runtime/systemd exit for each.
Do not infer success from queue admission or overwrite partial outputs. Review
lanes use scripts.start_common_physical_lane --lane N --batch K only AFTER
verified normal prior exit. Existing saved cases are checksum-verified/skipped;
never overlap a lane. Each3GiB,1440/1530/1560s, bounded service/watchers.

## Balanced data and next GPU batch

At05:20: 7,080 episodes,1,714,500 admitted rows, zero numerical failures,
the same two audited teacher-chart exclusions. ALL strata reached1,600 admitted
episodes (wind exactly1,600). The fixed8,000-episode collector continues unchanged.
This is expert-state coverage, NOT current-student DAgger or learned recovery.
Collection6 cgroup reached11GiB; measured sample5.77GBanon/3.22GBfile, zeroOOM/
OOM-kill counters. Evidence common-collection6-memory-20261106.json. Do not claim
adequate headroom or attribute the earlier peak solely to cache.

Read ops/common-large-dose-data-20261106.md and
ops/common-large-student-campaign-20261106.md. Packer/selection/file tests and
actual old-dose parity were already qualified. Existing chart exclusions are
verified in artifacts/verification/common-collection4-20261106/report.json;
new failures require audit, never fitting labels. No new chart failure is known.
Pack output: campaign/data/rows-1600000/report.json, where campaign is
artifacts/repertoire/common-students-20261106. Only a complete pack may feed
scripts.declare_common_large_campaign; the queued worker then seals separate
campaign/large-dose/campaign.json. Neither is complete at this entry.

The nine NEW fits are graph/MLP/GRU × seeds61106111/12/13, each16,384 updates,
same fresh initialization,16k normalization and~1.967M target-frame exposures.
No inherited/engineering/rejected actor; fixed exposure is not convergence or
complete row coverage. Original18-run JSON is immutable. All500 physical cases
per new fit remain required; no promotion or new final tests.

Campaign routing qualification is COMPLETE/PASSED at
artifacts/verification/common-campaign-routing-20261106/report.json. Reuse it
and the completed original CUDA/optimizer qualification; do not rerun them.
New scheduling wrapper scripts.start_common_gpu_batch has2 CPU-only tests
covering3 admission/budget cases; report at artifacts/verification/common-large-
launch-bounds-20261106/report.json. NoCUDA/optimizer in those tests. Source hashes
must match that report before launch. Runtime and learning math stay unchanged.

After inspecting ACTUAL completed pack/declaration, sources and retained pins:
`.venv/bin/python -m scripts.start_common_gpu_batch --campaign
artifacts/repertoire/common-students-20261106/large-dose/campaign.json --batch 1`
It launches bounded AIRA6GiBhost/4GiBVRAM, runtime--gpu UNPACED,
3GBallocator/whole-device7GBwatchdog/8GBcap,1440/1500/1530/1560s, absolute
service deadline and generic exact-PID watcher. Verify actual runtime admission,
allocator/pacing/telemetry; queued is not training. NIGHT ONLY; no daytime path.
No large-dose GPU fit is launched at this entry. For a later batch, verify actual
normal results/endpoint identities and save batchN/verified.json with passed:true.
Failed/signalled/missing-result actors cannot use normal-deadline continuation.

Use scripts.common_campaign_entry with explicit --campaign for fit-batch,
prepare-review,review,viewer. Original CPU lane launcher is for ORIGINAL18 only.
Do not overlap the current original review lanes. Preserve all fixed endpoints.

## Completed results — reuse, do not repeat

All18 original fits COMPLETE: graph/MLP/GRU×16k/160k×3seeds,16,384 updates each.
all-endpoints-verified.json pins their identities. Seven model reviews COMPLETE:
first seed all6, plus graph160k seed2. All3,500 trials fall before30s; zero
numerical invalids. Seed2 graph calm mean5.4256s; firstseed160k4.0236s. Remaining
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

Both retained motor pins and unopened final tests remain unchanged. Stable task
feedback is the goal; main learned muscle commands pass through the graph and
MLP/GRU remain diagnostic controls. No strong-shove or repertoire claim.

Use AIRA and task scratch, no unrelated jobs/priority stealing/paid compute.
Night stop launches08:15/jobs08:25/report08:30. Common GPU fitter is night-only;
separate qualified daytime work uses synchronized5/10ms and<10GB. Respect later
pauses. Record actual results/costs/artifacts/current ownership in progress.md.
