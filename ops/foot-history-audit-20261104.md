# Does recent fly-graph history expose recovering-foot motion?

Declared 4 November after the persistent-coordinate learning endpoint and local
action-authority audit completed. The actor is still a stateless graph readout;
temporal exploration and critic history did not give its deterministic motor
readout memory. The current-output linear audit predicted held-out vertical toe
velocity poorly. This motivates a separate, bounded representation diagnostic,
not another PPO run or a claim that memory will solve recovery.

Use exactly the eight saved recordings, time windows, fitting seed 761 and
excluded training seed 762 from the completed foot-feature v3 audit. Reuse its
actual targets and current-output predictions; do not repeat physics or that
completed fit. Construct one new diagnostic input by concatenating frozen graph
outputs at t, t-20 ms and t-80 ms from the same recording. Never cross episode
boundaries or use future observations. All admitted current frames have this
history available before the audit's 1.4-second start.

Fit one ridge regression, fixed 1e-3, with feature/target standardization from
fitting rows only. Check recorded mean actions exactly at every used history
frame and assert identical current times/targets to the old audit. Report pooled
and all four held-out recording errors in physical units and R². Save predictions
and provenance, never diagnostic weights or an actor checkpoint. Preserve the
old model and targets, and perform no regularization/lag sweep or selection.

History triples input dimension from 512 to 1,536; this is not a controlled
comparison of memory alone. One held-out training seed and linear decodability
do not establish useful policy feedback, causal explanation of falls, or learned
recovery. Even a clear gain only supports a separately declared actor-history
experiment with causal reset handling and unchanged physical gates.

CPU-only, two Torch/BLAS threads, bounded AIRA 2 GiB host cap, 540/600-second
supervisor/outer limits shortened to the overnight cutoff. No final/development
starts, optimizer, simulation or GPU. Preserve partial results on an engineering
failure and repair saved-output processing without recollecting physics.
