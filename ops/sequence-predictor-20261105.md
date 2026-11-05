# Causal sequence dynamics with intermediate supervision

The completed broader-direction endpoint improves native heel medians to
2.10/2.11/3.78 cm and action ranking to .673, but still fails accuracy and
confirmation (43/64, 67.19%). Preserve it as rejected, never a training initializer.
Adding data helped; the remaining error motivates a different representation.

Research context: [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html)
uses recurrent latent dynamics and multi-step training. [MBPO](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)
limits model use to short rollouts from real states to manage error. These are
methodological precedents, not evidence that our muscle model will improve. The
following deterministic supervised model is neither a reproduction of PlaNet's
variational objective nor an implementation of model-based policy optimization.

Use the SAME 7269 original and 3048 intervention fitting windows and 1791 offline
validation windows. No new native collection. Derive ten cumulative heel-position
and root-velocity changes at 20,40,...,200 ms from the saved full traces. Last
targets must exactly match the previous 200 ms labels. Keep all source/hash/split
checks and never include validation seeds 24/25/32 in fitting. A cache records
ordering, source hashes and exact endpoint parity. Preparation CPU2GiB,
runtime180/outer210/AIRA240 seconds.

Three independent fresh models (seeds56001/56002/56003): current physical state
plus explicit feet, 899 fields, feeds Linear899→128/SiLU/Linear128→128/Tanh to
initialize a 128-state GRU. Each 20 ms transition consumes the 138 actual grouped
muscle excitations and nine external-force components. A shared Linear128→9
head predicts cumulative change from the initial state after each transition.
No future command can influence an earlier prediction. No reference/teacher
clock or online teacher enters. The GRU belongs to an analysis predictor, not
to the fly actor. It does not predict the full physical state or contacts.

State normalization uses only fitting states; action normalization pools times
with shared channel moments; target normalization pools all ten horizons with
shared channel moments. All moments weight original and intervention distributions
equally, std floor .01. Batch32 original/32 intervention, mean MSE over all ten
targets, Adam3e-4, gradient norm clip1. Fixed20000 ensemble/60000 member updates.
This changes architecture and adds temporal supervision together, so any gain
cannot be attributed to only one. No rejected or engineering weights.

Qualify48 discarded engineering iterations and exact16→32 optimizer/RNG restore;
test causal command masking, independent batch histories, step/batch GRU parity,
all endpoint labels, fitting-only moments and wrong-data/method refusal. Reuse
unchanged native metric definitions. Test actual zero-update CLI/resume and
incomplete-review refusal, and automatic watcher attachment. Engineering weights
excluded. QualificationCPU2GiB/runtime180/outer210/AIRA240; launcherCPU2GiB/
outer240/AIRA270. Measure iteration cost before production, report an estimate.

ProductionCPU2GiB, one Torch/BLAS thread, noCUDA; learner900/runtime960/outer990/
AIRA1020 seconds per bounded segment. Atomic checkpoints every1024. If needed,
ordinary verified deadlines continue ONLY this fixed endpoint with exact optimizer/
RNG, never failed/signalled runs or selected intermediates. Watch each actual
runtime automatically. Respect later user pauses and nightly operational limits.

At complete endpoint report20/100/200ms accuracy from saved validation/native
traces. The existing200ms offline/native gates ALL remain mandatory, unchanged:
heel median<=2cm,p90<=6cm,velocity median<=.2m/s,p90<=.5m/s per stratum,baseline
improvement,paired-effect/ranking and70% confirmation with>=10 proposals.
Shorter-horizon reports are diagnostics, not a replacement or relaxed gate.
No native validation physics repeated. ReviewCPU2GiB/runtime240/outer270/AIRA300.
Inspect endpoint plots and horizon curves. A pass would still need unseen action
confirmation and contact prediction before planning. No controller promotion.

Roots: artifacts/dynamics/sequence-data-20261105,
artifacts/dynamics/sequence-predictor-20261105 and
artifacts/verification/sequence-predictor-20261105. Preserve retained motor pins
and unopened controller final tests. All later learned motor commands must go
through the fly graph. No sub-agents or duplicate jobs.
