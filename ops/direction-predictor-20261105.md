# Broader command-direction data for the analysis predictor

The explicit-foot endpoint is complete and rejected. Its frozen audit measures
2.03 mm median heel error on fitting interventions of amplitude .05, versus
42.99 mm on held-out modified commands at the same nominal amplitude. Recorded
validation error is 6.34 mm. States/directions/clipping differ, so this is a
generalization gap rather than a unique causal diagnosis. Do not resume it.

Collect nine NEW independent Rademacher directions per existing eligible fitting
start using NumPy seed 56107: three directions each at amplitudes .01, .025, .05,
both signs. Reuse exactly the original 127 starts, source states, ten-sample sine
envelope, excitation bounds, forces and native recorder. This adds 2286 examples
and 22860 native decisions. No new start selection or validation-seed collection;
24/25/32 remain excluded. Keep the previous 762 examples, yielding 3048 total
intervention rows with unchanged equal amplitude frequencies. Relative to the
previous fit, the intervention distribution gains directions, not more copies of
the old commands. No actor/teacher queries or optimizer during collection.

Reuse the completed original four-family baseline parity qualification and
sealed source/body/group hashes rather than repeating those trajectories. Save
the exact new proposal plan before physics and verify it shares the old case list
but not the old candidate commands. Keep strict warning/nonfinite/velocity guards,
full state/control/force/contact/clearance traces, contact measurement timestamp
lag and failure evidence. Require all 2286 examples finite with zero numerical
invalids; finite falls remain dynamics observations, not imitation targets.
CPU2GiB, runtime480/outer510/AIRA540 seconds. No CUDA.

Fresh same 2369-input explicit-foot three-model ensemble and zero extra-feature
columns; same seeds, architecture, target, Adam and 20000 ensemble iterations.
Use 7269 original windows and all 3048 native intervention examples with the same
32 original/32 intervention sampling and fitting-only equal-mixture normalization.
No weights from rejected or engineering models. Version direction-physical-
predictor-v1. Fixed 60000 member updates, CPU2GiB, one thread, learner900/runtime960/
outer990/AIRA1020. Only verified ordinary deadlines can continue this endpoint.
Never select intermediates or resume a failed/signalled fit.

Before production qualify 48 discarded engineering iterations: exact16→32
optimizer/RNG restore, updated sampling boundary/moments, 12 new trace/feature/
target rows, original input/target preservation, validation exclusion, fresh
initializer parity and changed-data refusal. Reuse old metric implementation.
Exercise actual zero-update CLI/resume/incomplete-review refusal and automatic
runtime-bound watcher service routing. All engineering weights excluded.

At complete endpoint re-predict the same 1791 offline and 128 saved native
development outcomes; no repeat native validation physics. ALL old accuracy,
paired-effect/ranking and 70% confirmation gates remain required. Preserve all
results and inspect plots. Even a pass requires separately declared unseen
action/contact checks before any planning. This model is analysis only, not a
fly motor actor; later deployed commands must still traverse the graph.

Roots: artifacts/dynamics/direction-data-20261105 (collection),
artifacts/dynamics/direction-predictor-20261105 (fit/review), and
artifacts/verification/direction-predictor-20261105. Do not duplicate owned jobs;
preserve all old artifacts, retained motor pins and unopened controller tests.
