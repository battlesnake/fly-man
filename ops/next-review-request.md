# Current handoff — 9 November 00:45

Read docs/status.md and docs/gpu-baseline-plan-20261108.md; check actual Tallinn
time/latest messages/pause/hold and BOTH AIRA scopes/queue before launch. No agents,
duplicates, priority changes, paid compute or unrelated jobs. All old fits are
closed. No active owned jobs at00:44; post-exit GPU process list empty. The night
window is open, but a new path still needs qualification. Stop launches08:15,
jobs08:25/report08:30. Daytime pacing remains separately qualified only.

NEW verified milestones (do not repeat):
1. Optional NVML call trace,2new+4affected CPUchecks passed. 1024-world cache-only
   diagnostic32cycles passed,87memorycalls/max31.65ms, samplegap0.304s,
   devicepeak2.270GB. Zero integration/inference/learning. This is NOT full-physics
   telemetry admission. ops/warp-telemetry-trace-20261109.md and artifact review.json.
2. ResidentResetBank adapter,3new CPUchecks passed. Actual4-world GPU reset passed:
   all150worldfields exact,12untouchedcontacts across15payloadfields preserved,
   rebuildvalid, exactly8GPUsubsteps. ops/warp-resident-reset-20261109.md;
   artifacts/verification/warp-resident-reset-20261109/gpu/verified.json.
3. New saved-state GPU feature check FAILED at its unchanged2e-5 tolerance:
   58/9216entries, allactuator-length, maxnormalized4.84288e-5. Workerexit1 with
   normalruntimecleanup, not a pass. Other observationgroups/mechanics satisfy
   tolerance in saved-output audit. No integration/teacher/inference/optimizer.
   ops/warp-observation-parity-20261109.md;
   artifacts/verification/warp-observation-parity-20261109/{failure.json,
   comparison.npz,precision-audit.json,failure-audit.json}. Preserve all bytes.
   CPU audit6cache refreshes/zero integration shows inputfloat32rounding does NOT
   explain away the58mismatches; equivalentlengtherror~0.969micrometres. No changed
   tolerance or GPU replay. Actualintegration-state nonmutation assertions were
   after the failed observation assertion, so do not claim that subcheck passed.

Next concrete work: inspect Warp actuator/tendon length arithmetic against native
and establish a justified physical precision budget before a separately declared
recheck. Never relabel the original failure or blindly repeat it. Then compose
real batched observations/mechanics/reset with the prepared collector; sustained
integration telemetry and actual PPO throughput remain pending. Default telemetry
unchanged, optional tracing uses HUMAN_FLY_NVML_TRACE with a NEW exclusive file.
The earlier large-Warp monitor failure remains unexplained, not solved by these
small integration/cache checks. GPU cap7GBwatchdog/8GBhard at night unchanged.
Both retained actualcheckpoint/pin hashes verified at00:44; finals unopened.

The CPU imitation diagnostic has COMPLETED its fixed 262144 updates / 31478817
target frames. Segment2 result says fixed-endpoint, diagnostics finished all ten
predeclared passes, active cursor null. Normal AIRA exit0 and systemd inactive /
success confirmed; original supervisor3949868 gone and watcher3 inactive/success.
Both owned AIRA sections were empty at training closeout. No segment3 or extra fit;
stale continuation alarms are satisfied. Finalcheckpoint:
5d58c0fe3df89d2327d8975319bfe16f5fed8e35c40fcd93b2bf5512f3fe84aa.

Final full losses: train0.00460205253, validation0.00488806569, covering
1279500/320500rows. Held-out loss falls16.3% from halfway and58.9% from16384;
all six source trajectories/four conditions improve. No physical recovery,
new-style generalization, data-dose benefit or controller promotion follows.
Segment2 runtime: artifacts/runtime/imitation-optimization-segment2-20261108.
Outputs: artifacts/repertoire/imitation-optimization-20261108/segment1 and segment2.
Parent checkpoint6ba39e4f5d7af2ca3d6877174d7a3da57b72ddaa015e1122fd0cc657cc226daa
and old fullpasses must remain unchanged. Original exit verification preserved.

Final checkpoint audit PASSED; normal outer/AIRA exit0,2.068s/421724160bytes
peak,1GiB reserve. Metadata/state only, no inference/updates/physics. Final
exit-verified.json binds audit, normal host exit, ten saved fullpasses and empty
owned sections at21:57. Both retained actual checkpoint hashes match; prior
segment1 checkpoint and fullpasses unchanged. No repeated engineering checks.

NO ACTIVE OWNED JOBS at closeout: BOTH AIRA running/queued sections empty.
The final summary completed once using saved segment1+segment2 reports, normal
outer/AIRAexit0:1.122121s/100147200bytespeak under512MiB. Final losses.png actually
inspected: all five evaluation points, six decreasing source lines and four
condition comparisons present/readable, explicit one-seed/no-physical-evaluation
label. Receipt artifacts/analysis/imitation-losses-20261108/through-262144/inspection.json;
report.json and losses.png there. No rerender/re-evaluation required. This diagnostic,
its training and its alarms are CLOSED. No further watcher or automatic segment3.

Next development priority remains the real resident GPU backend and actual-workload
telemetry, then bounded parity/throughput qualification before PPO scale. CPU
collector/reset/GAE checks are already passed; they grant no GPU admission. Do not
launch a longer imitation fit or another architecture matrix automatically.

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
Historical segment2 is now complete; its alarms are satisfied. Frozen fitting
source hashes remain preserved. Saved-loss summarizer now validates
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
fit above has completed and its full-partition learned losses are recorded above.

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
