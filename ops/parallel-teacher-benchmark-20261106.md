# Measure current quaternion teacher collection before a larger dataset

This is the first implementation milestone after the design review, not another
predictor fit. The older serial/two-thread native graph benchmark is already
complete; reuse it. This new test covers the CURRENT quaternion body plus the
qualified scalar-teacher feedback adapter and physical-state observation path.

Eight fixed training-only cases: source seeds20–27, indices120,130,...,190;
one2-second closed-loop teacher trajectory each, using the existing seeded mild
pulse for odd seeds. These case/index pairs were not the old fixed index100
teaching qualification. Compare serial execution with four threads, independent
TeacherWorld/model/data/teacher state per worker, one Torch/BLAS thread. Load worlds
sequentially, include and separately time setup. No shared mutable simulator or
teacher state. Save compact x/y arrays and final state for this small benchmark.
Compare all actions/observations/final states exactly between schedules. A mismatch
is a failure to investigate, not an excuse to loosen a model's physical gates.

At most1600 new native control decisions; stop a case at first physical failure
or numerical/teacher-chart error, record its reason, and do not admit its rows
as successful teaching. A teacher success is not student walking. No graph actor,
optimizer, final-test seed, pose write during integration or root assistance.
Report actual throughput including teacher queries, worker occupancy, RSS/setup
and teacher completion, with start-condition provenance. This measures1/4-worker
performance; it does not justify claiming16-worker scaling. Test8/16 only after
memory and responsiveness measurements support them, under AIRA admission.

CPU-only,4GiB host, outer300/AIRA330 seconds, one Torch/BLAS thread, bounded job.
Root artifacts/verification/parallel-teacher-pool-20261106. NoGPU. Reuse existing
teacher qualification; no repeated old physics or launch/watch qualification.
The same job may first run the new statistics unit tests and summarize existing
student/balance trials; those use saved results, not new physics or old gate changes.

The first launch hit its 4 GiB cap while eagerly loading eight worlds, before
any physics. Its source and supervision receipt remain in the original output
directory. The repair constructs only one world for serial collection and four
for parallel collection, fully resetting each worker between cases. Counter
deltas distinguish per-case work from reused-world lifetime counters. The same
eight cases and physical comparison are unchanged; no repeated physics.
The four statistics tests and saved-report summaries passed and are not rerun.
