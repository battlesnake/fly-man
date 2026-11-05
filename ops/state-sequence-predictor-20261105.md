# Broader fitting-state coverage for short physical/load forecasts

The rejected load-supervised endpoint958716f1… passes ranking.765 and33/42
confirmation78.57%, but heel accuracy and load-onset F1.656 fail. Its completed
frozen audit finds fitting onset F1.916 and .05-amplitude heel median8.45mm versus
30.82mm on held-out modified proposals. The predeclared fitting-quality check
supports broader states as the next hypothesis, not a proven causal explanation.
Missing onsets occur for one-sample, longer and right-censored loading episodes;
no event smoothing or relaxed gate is justified by that audit.

Add native interventions at256 NEW starts from the same32 fitting episodes;
validation seeds24/25/32 stay excluded. For each episode, list indices i whose
next20 recorded decisions remain before recorded fall/end, with current root
height>=.65m, excluding all previously collected indices25/65/85/140. Select eight
evenly spaced ranks across that eligible list (rounded linspace from first to
last); require at least eight unique starts. Freeze/hash the full plan and all
command sequences before stepping. Never select starts by a model's error on
opened validation data. All new case IDs must be disjoint from old collection.

Seed56108 gives three fresh Rademacher138-command directions per start, one at
each amplitude .01/.025/.05, both signs, the same ten-step sine envelope and
reachable excitation clipping as earlier collection. Six proposals per start,
1536 windows/15360 native20ms decisions, no repeated old command proposals or
baseline physics. Reuse the four completed source-family baseline alignment
checks and qualified full integration-state reset. Keep native model, group map,
force schedule, contacts and solver settings unchanged. No actor/teacher/optimizer
calls or root assistance. Save full states, actual commands, forces, heels and
foot-load timestamps. Refuse numerical warnings/nonfinite states; preserve partial
failures. Admission requires all1536 finite windows and zero falls. Do not silently
resample failed starts. This changes state coverage and introduces fresh random
directions together; do not attribute effects solely to state diversity.

Collection CPU2GiB/runtime300/outer330/AIRA360 (estimated2min from previous native
throughput, not a measurement). A new cache combines fresh raw inputs, ten physical
targets and actual10%-body-weight load labels with the completed old caches;
no repeated old preparation or simulation. Verify all source hashes, sample order,
200ms endpoint identity,2ms solver lag and validation exclusion. Original7269
windows still have masked missing-load labels. Total fits11853 windows:
7269 original plus4584 native interventions. Offline validation1791 unchanged.
Cache CPU2GiB/runtime180/outer210/AIRA240.

Fresh SAME899-state encoder/147-input GRU/physical head/zero-initialized load head,
seeds56001–56003, .1 masked BCE, original physical MSE, Adam3e-4,clip1,
32original/32intervention batches, fixed20000 ensemble/60000 member updates.
Recompute only fitting equal-mixture shared temporal normalizers on expanded data.
No rejected/engineering weights. Initial network weights match the previous fresh
architecture, but changed data normalizers mean raw-state predictions need not be
identical. All deployed learned motor commands remain through the fly graph;
this is an analysis predictor, not a motor actor.

Method qualification reuses sealed prior contact/causality tests, checks new data
and independent normalization moments,12 actual new prefixes, actual48 engineering
iterations/exact16→32 optimizer/RNG restore, changed-data refusal and review route.
Run undefined-name static checks on all new routes, then actual zero-update CLI/
resume/incomplete-review refusal and automatically bound watcher checks. Separate
review computation must use the corrected metadata reference. No old qualification
learning or physics repeats. Engineering weights excluded.

Production CPU2GiB, one thread, noCUDA,900/960/990/1020s learner/runtime/outer/AIRA.
Atomic1024 checkpoints; only ordinary verified deadlines may resume SAME endpoint
with exact optimizer/RNG. Bind watcher to actual runtime. Never resume failed or
signalled actors/models or choose an intermediate. Respect later pauses/resources.

Complete endpoint review uses the SAME saved offline1791/native128 outcomes, no
new validation physics. ALL earlier200ms physical accuracy/effect/ranking/70%
confirmation gates and loaded/unloaded F1>=.9 per stratum, pooled onset F1>=.9
with>=10 observed onsets and40ms matching remain mandatory. Preserve censoring
and2ms load lag; load-bearing onset is not geometric touchdown. Do not relax or
silently tune gates on repeated opened development results. Review CPU2GiB/
runtime240/outer270/AIRA300; inspect all six plots. Even a pass requires separate
unseen state/action/contact confirmation before planning. No motor or robust
recovery admission. Both retained pins and unopened controller final tests stay.

Roots artifacts/dynamics/state-data-20261105, state-sequence-data-20261105,
state-sequence-predictor-20261105; qualification artifacts/verification/
state-sequence-predictor-20261105. No sub-agents or duplicate work.
