# Native teacher process scaling

The serial/four-thread benchmark is COMPLETE: 104.44 versus 83.72 decisions/s,
eight of eight two-second teacher cases completed in both schedules, all saved
actions/observations/final states exactly equal. It used 1,600 decisions and no
optimizer. Four threads do not establish useful scaling. Its 4 GiB scope peaked
at 3,921,736 KiB; no adequate reserve is claimed for a larger thread pool.

Test a different execution backend: four independent spawned Python processes,
one Torch/BLAS thread each. Each constructs one qualified TeacherWorld and handles
two cases with full resets. A barrier separates setup from collection timing.
Use the exact saved serial arrays for comparison; do NOT rerun serial or threaded
physics. At most 800 new decisions, same eight fitting cases, no actor/optimizer.
Report per-worker and aggregate scope memory, setup, decisions/s, full case
completion and exact parity. A mismatch is an engineering result to investigate.
Do not extrapolate to 16 processes or promote these short teacher traces as a
robust learner. Source hashes and baseline report are checked once at entry.

Script: scripts.benchmark_teacher_processes. Output:
artifacts/verification/parallel-teacher-process-20261106. CPU only, 8 GiB host
reservation/cap, runtime 330 / outer 360 / AIRA 390 seconds after admission.
Inspect both host AIRA sections before launch and respect shared admission.
No priority stealing, sub-agents or GPU. Bind the reusable completion watcher to
the actual owned supervisor, then use this measurement to choose a collection
backend and resource allocation for the larger common sequence bank.
