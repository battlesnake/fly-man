# Current handoff — 8 November 18:45

Read [status](../docs/status.md) and [the active plan](../docs/gpu-baseline-plan-20261108.md).
Check actual Tallinn time, latest messages, pause/hold markers and BOTH host AIRA
sections. Overnight batch CLOSED at08:15:44. The user explicitly authorized further
Claude-plan preparation and launches when ready. Daytime CPU and separately
qualified paced GPU work retain authorization. The room alarm is already satisfied.
No agents, duplicate work, paid compute, priority changes or unrelated-job changes.

ACTIVE OWNERSHIP: human-fly-imitation-optimization-20261108, supervisor503726/start26345496.
At18:44 it is RUNNING,177,920loggedupdates/21,365,300targetframes. Full passes at
0/16384/65536/131072 complete. At131072 train0.00563936/validation0.00584165,
versus0.00677603/0.00688012 at65536 (16.8%/15.1% further reduction). All6validation
sources improve14.2–16.2%; all4conditions improve13.7–15.8%; wind still hardest.
New saved analysis/actual plot inspected at
artifacts/analysis/imitation-losses-20261108/through-131072/inspection.json.
Do not repeat completed summaries. No physical recovery/data-dose benefit or
checkpoint-selection claim. Next full pass is fixedendpoint262144.
No other owned running/queued compute. No new GPU work.
Config artifacts/repertoire/imitation-optimization-20261108/config.json;
output segment1 there; runtime artifacts/runtime/imitation-optimization-20261108.
Fresh CPU MLP seed81108011,262144fixedupdates, train-only normalization, full losses
at0/16384/65536/131072/262144. One thread/2GiB/7hworker/8habsolute until20:07:41.
Generic watcher8 active with exact PID, review19:38:11 or exit, manifest-hour8.json
and watch-hour8-result.json in runtime directory. Seventh live review complete, sources
unchanged, live checkpoint observed/hash recorded, no worker exit yet. Initial8h watcher deadline
was rejected by its1h limit; original manifest preserved, learner was not restarted.
If still running at review, inspect progress and rearm the SAME watcher; no new fit.
Only normal deadlines may resume SAME optimizer/RNG/partial-loss cursor in a NEW
output, through scripts.train_imitation_baseline with the same config and verified
checkpoint. No failed/engineering weights or automatic fresh retry. No promotion.
If a normal deadline occurs before262144, the driver writes only NEW full-pass
files into the new segment and retains prior diagnostics in its checkpoint. Keep
all prior lossfiles in their original directories. The saved summarizer now accepts
repeated --input arguments (e.g. segment1 and a verified futuresegment2), requires
exactly one report per declared update/partition, and refuses missing/duplicate or
changed identities/counts. Three synthetic input tests PASSED, normalAIRA/outerexit0,0.081s,14.3MBcgrouppeak
under128MiB (largestprocessRSS20.9MB). Receipt:
artifacts/verification/imitation-summary-segments-20261108/report.json. Do not copy
old reports into the new output or rerun passed full evaluations. This preparation
neither approves continuation before actual normalexit nor changes the learner.
The7hworker deadline is approaching; actualexit/result controls continuation, not
an estimated clock. Prepared but NOT launched/approved:
artifacts/runtime/imitation-optimization-20261108/continuation-readiness.json.
It records existing qualification receipt hashes, exact future --resume/NEWsegment2
arguments and same2GiB/one-thread/7hworker/8hservice limits. Before any launch require
normal old systemd/AIRAexit0, no old populated scope or existing queuedcontinuation,
ordinary-deadline result with complete:false, matching config/finalcheckpoint hash,
and unchanged source/pause/pin identities. Compute a NEW absolute deadline at
launch; do not copy the old20:07:41 service bound. Restore exactoptimizer/RNG and
partialdiagnosticcursor; no repeat qualification/old fullpasses or fresh initialization.
If failed/signalled/missing/uncertain result, preserve it and do not resume.



CPU probe COMPLETE:36 discarded updates, exact disk restore;32timedupdates2.450s.
New driver partial-loss/optimizer restore and2loss-accumulator tests passed.
GPU probe FAILED afterONE discarded update:1.208s cold synchronized host-wall block;
setup1.007s. Monitor normal/0.910GBpeak, allocations released. Preserve review at
artifacts/verification/imitation-baseline-cuda-20261108/review.json. No unchanged
retry or GPU fit admission. This does not fix the older Warp monitor failure.
Batched mechanics2saved-state CPUchecks passed; no GPU parity or new physics.
Five additional synthetic CPU transition/reset-boundary checks passed in
artifacts/verification/batched-transition-20261108/report.json. Actual final-state
values are captured before reset; timeout bootstrap and world-local recurrent
memory resets checked. Stateless critic only, GPU reset adapter still pending.
Fit cgroup has0OOM events;0.299GB anonymous/1.783GB file cache and~7.5% memory
pressure stalls. Leave declared resources and frozen fitting sources unchanged.
Five new batched_collector synthetic CPU checks PASSED, normal AIRA/outer exit0,
2.924s/305MB peak. Receipt artifacts/verification/batched-collector-20261108/report.json.
Action-time snapshots, actor memory/episode continuity across chunks, GAE and a
retained-buffer memory guard now compose with the tested reset boundary. No physical
steps, learned inference or optimizer. Stateless critic only. GPU backend/parity,
recurrent critic, sequence optimizer and complete simulator/RNG disk restore remain
pending. The budget is tensor payload, not total device/process memory. Do not
repeat these passed tests or treat them as GPU/production collector admission.
At18:44 the fit is the sole owned scope; queue empty, watcher8 active. Frozen fitting
source hashes still match. Continue backend preparation while it runs. Saved-loss summarizer now validates
full predeclared passes/partition hashes/group counts and writes a NEW output only.
CPU summary through65536 exited0 normally,4.717s; peak hit384MiB cap (largest process
RSS88.6MB). Use512MiB for future analogous rendering, not a repeat of this result.
No model weights loaded. Console scope-integrity unverified, containment enforced;
inspection receipt preserves both without overstating the containment audit.
Updated summary through131072 used unchanged tool with new output; normalouter/
AIRAexit0,1.539s,122.4MBpeak under512MiB. Actualplot inspected, no missingpoints;
left update ticks crowded near100k/120k, exact values remain inreport. No rerender
needed for this descriptive review. Physics/inference/optimizer/GPU costzero.


Resident batched_reset bookkeeping:4new synthetic CPUtests PASSED, normal outer/
AIRAexit0,2.719s,406MBpeak. Receipt artifacts/verification/batched-reset-20261108/report.json.
Snapshots selected templates before callback mutation; restores selected world
fields and shared contact owners/count after upstreamreset, including worldzero
count clearing and existing holes. No .numpy host download. Scalar validation may
synchronize; this is NOT GPU performance/parity admission. The actual Warp adapter,
contact payload isolation, stream ordering and pacing remain pending. No physics,
inference/optimizer or GPU work; do not repeat these passed synthetic checks.
At15:58 fit cgroup0OOM;0.301GBanon/1.781GBfile,60sCPU/memory/IOpressure14.1/6.4/5.4%.
Some I/O counters unavailable, recordednull; declared fit resources/sources unchanged.


Saved-data split COMPLETE, no rerun: artifacts/analysis/imitation-split-20261108/verified.json.
Fresh-fit train1,279,500/validation320,500 rows, 24/6 whole archived source trajectories.
Validation seeds12,13,14,15,25,37 chosen by fixed salted source-hash ranking, not loss.
Train-only normalization saved; old normalizer contains14 validation episodes and
must not be used for this fresh baseline. All old fits saw these rows; no retrospective
held-out claim. Three tests passed and actual audit exited0 normally (56.931s).
Scope peak reached1GiB; allow1.5GiB for future similar scans or release mapped pages,
without repeating this completed audit. Both owned running/queued sections empty.
Split-aware sampler/evaluator and cost screen are now complete; the diagnostic
fit above is running and its first full-partition learned losses are recorded above.

Daytime continuation: batched task reward/boundary/GAE tests passed4; Linux-local
telemetry timeout/latched-failure tests passed4. See artifacts/verification/daytime-components-20261108/report.json.
No new physics, optimizer, teacher or GPU work. GPU telemetry remains unqualified
under Warp; the CPU component tests do not change that. No Windows executable calls.

Renderer settings check COMPLETE: six browser checks passed under SwiftShader,
wide/glass/full-fall screenshots inspected; receipt artifacts/verification/room-renderer-settings-20261108/pipeline-complete.json.
All owned compute sections empty after inspection. Generic watcher already exited;
any queued alarm for this exact job is satisfied, do not rerun it. Original startup
failures are preserved. One successful pass does not prove the causal startup fix.
No GPU compute or native physics was used. No learned motor or navigation claim.

The user's 8 November review supersedes ALL old recurrent alarms. The CPU recurrent
run stopped by decision after verified segment 10: no 11/12 or 600-case evaluation.
The shallow run stopped after 14: no 15. The old 100k baseline is preserved and
unfinished. The 27 fits, collection and predictors remain closed. Preserve both
pins and final tests. BC initialization is allowed for newly declared diagnostic
arms; never restore failed actors or choose intermediates. Main learned motors
remain graph-based.

Current blocker: GPU telemetry under Warp. Three CLI attempts and one persistent
NVML attempt exceeded their three-second deadlines. The new reader passed four
fault tests, 20 runtime regressions and a 45-second dense-MLP load, but that result
did not generalize to Warp. Default CLI remains unchanged. Opt-in NVML is experimental,
not long-run Warp admission. Do not relax caps/freshness or blindly retry. Read:

- artifacts/verification/mjwarp-scaling-nvml-20261108/failure-audit.json
- artifacts/verification/mjwarp-scaling-summary-20261108.json

Saved results: 16/64-world points complete; 256 resident point complete at 3,801
aggregate decisions/s. Partial points: 256 host has 32 interval sums at 1,452/s;
1,024 host has 12 intervals at 1,809/s; resident has 30 intervals at 9,092/s.
4,096 was not attempted. These fixed-input workloads exclude real RL costs.
Recorded cost: 648,016 GPU physical substeps, plus up to 184,320 unknown unfinished
substeps; zero optimizer, teacher or native integration. Observed device peak
2.53 GB, host 3.27 GB; 4 GiB reservation and 7/8 GB watchdog/cap unchanged.

Next: diagnose monitoring under the actual workload, then GPU observation, reward,
termination and selective-reset parity, followed by full PPO throughput. Three
CPU batched-observation checks passed; do not repeat them. GPU entry remains
unqualified. Prefer one bounded driver with checkpoints, measured reservations
and one exact-resume qualification per changed method.

web/game now contains a manual kinematic slice. Four tests and six initial browser
checks passed. Initial visual occlusion is corrected in source, but v2 was queue-
interrupted and v3 timed out during startup before scene checks. No fourth unchanged
retry. Corrected visual acceptance is now complete; the 10 Hz perception interface and
render latency remain unfinished. Preserve failures; make no learned-skill claim.

New progress is short; old logs/status are byte-identical archives and historical
ops paths are preserved. Night stop launches 08:15, jobs 08:25, report 08:30.
Continue substantive implementation and save actual results, costs and ownership.
