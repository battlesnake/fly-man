# Causal dynamics with auxiliary foot-loading supervision

The completed sequence endpoint is rejected: native heel medians 2.20/1.91/3.98 cm,
ranking .709 and 39/57 confirmations (68.42%). Preserve it; no resume or selected
intermediate. Forecast errors grow over the 200 ms window. Earlier contact audits
associate larger errors with loading/airborne feet, without identifying a cause.

[ContactNets](https://proceedings.mlr.press/v155/pfrommer21a.html) studies structured
representations for discontinuous contact dynamics. It motivates treating contact
explicitly, but the small auxiliary classifier here is not that paper's implicit
contact solver, complementarity loss or a reproduction of its results. No external
code, assets, new simulation, actor update or model control is included.

Keep the qualified causal sequence architecture, physical inputs, normalization,
all ten physical targets, fresh seeds, batch 32 original/32 intervention, Adam3e-4,
gradient clip1 and fixed 20,000 ensemble/60,000 member updates. Add only a shared
Linear128→2 foot-loading head on each GRU hidden state, initialized to zero after
the original physical modules. The physical output must initially match the fresh
sequence model exactly. Its extra loss is **0.1 times mean binary cross entropy**
over actually labelled feet/times. Total loss is the previous normalized physical
MSE plus this auxiliary loss. No class reweighting, changed sampler or new data.
All models start fresh; the rejected sequence weights are forbidden.

Labels come only from the existing 3048 native intervention traces. A foot is
load-bearing when its saved normal force is at least 10% of model body weight.
This is a load threshold, not first geometric touchdown. The 7269 original
windows lack saved solver loads: keep NaN missing labels and an explicit false
mask; never train them as unloaded. Saved force timestamps are 2 ms earlier than
the corresponding physical-state samples. Retain this lag and predict load at
18,38,...,198 ms while physical targets remain at20,40,...,200 ms. No forward solve
or invented force reconstruction. Cache all labels/masks/source hashes, counts
and threshold before learning. Reject missing/nonfinite intervention loads or
misaligned timestamps. The held-out32 native starts are never fitting labels.

Data preparation CPU2GiB, runtime180/outer210/AIRA240. Method qualification reuses
completed base causality/data checks and verifies exact initial physical parity,
missing-label masking/gradient behavior, contact loss, actual48 iterations with
exact16→32 optimizer/RNG restore, new version/refusal and native contact review
routing. Synthetic event tests cover early/late, missing/spurious and censored
load transitions. Actual zero-update CLI/resume/refusal and automatically bound
watcher checks precede production. Engineering weights excluded.

Production CPU2GiB, one Torch/BLAS thread, noCUDA; learner/runtime/outer/AIRA
900/960/990/1020 seconds. Atomic checkpoints every1024. Verified ordinary deadlines
alone may continue the SAME endpoint with exact optimizer/RNG, never failed or
signalled models. Automatic watcher binds actual host runtime/PID/start ticks.
Respect later pauses, existing GPU limits and owned scopes plus queued requests.

At complete endpoint reuse saved1791 offline and128 native physical outcomes;
ALL original200ms accuracy/effect/ranking/70% confirmation gates remain required.
Also report predicted load states with a fixed sigmoid>=.5 threshold, classwise
precision/recall/F1 and balanced accuracy per calm/noise/pulse stratum. Require
loaded AND unloaded F1>=.9 in every stratum. No threshold tuning. Load-onset events
are rising edges between samples within each foot/branch window: first-sample
loaded feet are explicitly left-censored, and no event is invented beyond the
last sample. One-to-one matches allow <=40ms, recording signed timing errors,
missing and spurious events. Require pooled onset-event F1>=.9 and at least10
observed onsets; report per-stratum counts and censoring. These are load-bearing
onsets, not proof of true touchdown timing or completed steps. Finite predictions
are required. No native physics repeats or relaxed physical gates.

Review CPU2GiB/runtime240/outer270/AIRA300, then CPU plots with horizon/contact
confusions/timing and representative failures. Inspect images. Even a pass is
opened-development evidence, requiring separately declared unseen interventions
and geometric/contact checks before planning. No controller/recovery admission.
All later learned deployed motor commands must continue through the fly graph.
Preserve both retained pins and unopened controller final tests. No sub-agents.

Roots: artifacts/dynamics/load-sequence-data-20261105,
artifacts/dynamics/load-sequence-predictor-20261105,
artifacts/verification/load-sequence-predictor-20261105.
