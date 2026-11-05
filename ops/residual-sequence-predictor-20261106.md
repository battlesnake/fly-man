# Current-velocity residual sequence predictor

The fitting-only velocity audit completed and supports this single fresh test:
equal-mixture centered heel-target variance falls to .5255 of its original value;
original/intervention ratios .4684/.5956. At200ms the ratio is .8711, so most
benefit occurs earlier. Some lateral/vertical components get worse. This is
not evidence of learned forecasting or contact accuracy. Reuse the audit and
qualified WORLD calcn velocities; no new data, forward solves or integration.

Predict heel displacement as h*v_heel(0) plus a learned residual. The GRU's six
heel outputs represent residuals scaled by the ORIGINAL displacement standard
deviations, without a residual mean. At the model API boundary return
head + (h*v0 - original_y_mean)/original_y_std for heel fields, and the original
head for the three root-velocity-change fields. Review de-normalization therefore
returns h*v0 + original_y_std*head for heels. Physical MSE weights, target arrays,
input/output normalization, root outputs and reviewer remain unchanged. We do
not silently increase short-horizon loss weights by re-normalizing residuals.
The output shortcut uses current physical velocity only, no future information.
This is a prediction model, never a bypass of the graph motor path.

Everything else matches the transition-weighted method: three fresh causal GRUs,
899 current fields,128 hidden units,10 steps of147 command/force fields, physical
9-vector plus2 load logits per step, same7269 original/4584 intervention rows,
32/32 sampling, seeds56001–03, Adam3e-4, clip1, transition-weighted auxiliary
BCE (.1 global,4 on valid changes), and fixed20000 ensemble/60000 member updates.
Missing loads stay masked, first-frame event censored, threshold.5 unchanged.
Initialization uses fresh original random parameter draws; no rejected or
engineering model. Initial heel predictions change by the declared shortcut;
initial root/load predictions and all trainable parameters must match exactly.

Before production, qualify independent raw-unit reconstruction, zero residual
head baseline, unchanged physical loss scaling, root/load parity, causal-prefix
behavior, fixed-buffer refusal and exact16→32 optimizer/RNG continuation over48
engineering iterations. Check identical data/norms and reuse sealed prior checks.
Then actual zero-update CLI launch/resume/incomplete-review refusal and automatic
runtime watcher checks must pass. Engineering weights are excluded. Seal all
new source hashes without modifying any old qualified source.

Use scripts.start_residual_sequence_predictor, with1800s admission bound and
1920s launcher timeout. CPU-only one Torch/BLAS thread,2GiB; learner900/runtime960/
outer990/AIRA1020s. A normal deadline may continue only the SAME fixed endpoint
with saved optimizer/RNG. Failed/signalled/rejected models cannot resume; no
intermediate selection. Respect pauses and08:15/08:25/08:30 nightly wind-down.

At completion use scripts.review_residual_sequence_predictor --training
<completed segment>, CPU2GiB/runtime240/outer270/AIRA300. Re-predict the existing
1791 offline/128 saved native outcomes, no repeated physics. Build
scripts.plot_residual_sequence_predictor_review and inspect all six plots.
All original200ms gates remain required: heel median<=2cm/p90<=6cm, velocity
median<=.2m/s/p90<=.5, offline>=20% improvement over baseline, paired-effect
median ratio<=.8, ranking>=.6 and>=70% native confirmation with>=10 predicted
improvers. Loaded/unloaded F1>=.9 in each stratum and onset F1>=.9 with>=10
observed events,40ms matching/censoring are also required. Shorter horizons do
not replace200ms gates. Even a pass requires separate unseen action/contact
confirmation before planning. Preserve retained motor pins and closed finals.

Transition-weighted a07392ec and all earlier endpoints remain rejected. The
audit, review, plots and collection are complete and must not repeat. This
experiment has no motor/teacher updates, model control or recovery claim.
All later learned deployed commands still pass through the fly graph. Use AIRA,
task scratch under/home/mark/tmp, bounded jobs, no sub-agents or paid compute.
