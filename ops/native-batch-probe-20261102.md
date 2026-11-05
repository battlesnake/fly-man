# Native CPU batch feasibility probe

Independent four-world GPU runs showed small first-step differences growing
substantially during two seconds of feedback. Native evaluation remains the
recovery authority. Before assuming GPU simulation is the best training path,
measure a modest CPU alternative with the existing verified `RecoveryEnv`.

Use the fixed qualified supervised readout, four training-phase starts 700–703,
and four scenarios: calm, 20 N/0.5 s back shove, and opposite 100 N/0.1 s shoulder
jabs. Each episode runs at most four seconds or until its original physical
termination. Run serial environment stepping and two concurrent worker threads,
with identical batched graph inference, observations and centroidal rewards.
Save actual state/action arrays, applied pulses, counts and timings. Require
bitwise serial/threaded parity; do not adjust tolerance to call them equivalent.

This is a performance/engineering probe, not a new learner, native acceptance
suite or candidate selection. No extra training data is fitted. Time includes
inference, observations, physics and rewards; initialization and final compression
are separate. Budget five minutes under the CPU supervisor, four GiB host memory,
two Torch threads and at most two environment workers, no GPU allocation. Native
physics throughput and threaded speedup are unknown until measured.
