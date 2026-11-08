# Current handoff — 8 November 10:46

Read [status](../docs/status.md) and [the active plan](../docs/gpu-baseline-plan-20261108.md).
Check actual Tallinn time, latest messages, pause/hold markers and BOTH host AIRA
sections. Overnight batch CLOSED at 08:15:44; no owned running/queued jobs or
reported GPU processes. No new overnight experiments. Explicit daytime CPU and
separately qualified paced GPU work retain their existing authorization. No
completion watcher was installed because both jobs exited before attachment.
No agents, duplicate work, paid compute, priority changes or unrelated-job changes.

Daytime continuation: batched task reward/boundary/GAE tests passed4; Linux-local
telemetry timeout/latched-failure tests passed4. See artifacts/verification/daytime-components-20261108/report.json.
No new physics, optimizer, teacher or GPU work. GPU telemetry remains unqualified
under Warp; the CPU component tests do not change that. No Windows executable calls.

Only new pending job: human-fly-room-renderer-settings-20261108, CPU1GiB,
150s AIRA/600s absolute queue+execution. Console/scope use the same prefix in
artifacts/runtime; output artifacts/verification/room-renderer-settings-20261108.
The preceding diagnostic localized the stall to WebGL2 context creation. This
changes launch settings to match the existing saved-clip checker, retaining
softwareSwiftShader. Inspect actual exit/report/trace and screenshots before visual
acceptance. Preserve failures; no unchanged retry. Existing generic watcher is attached: artifacts/runtime/room-renderer-settings-20261108-watch/manifest.json
(supervisor3345541, watcherPID3364833). Job admitted and running at the latest check.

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
retry. Corrected visual acceptance, the 10 Hz perception interface and render
latency remain unfinished. Preserve failures; make no learned-skill claim.

New progress is short; old logs/status are byte-identical archives and historical
ops paths are preserved. Night stop launches 08:15, jobs 08:25, report 08:30.
Continue substantive implementation and save actual results, costs and ownership.
