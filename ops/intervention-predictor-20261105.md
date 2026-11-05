# Fresh predictor with native intervention coverage

The first predictor passed recorded-sequence accuracy and failed the separate
native intervention test: median normalized effect error2.29 (zero-effect
forecast=1), improvement Spearman.063, only1 predicted improver. All1320 native
decisions were finite;32 baseline matches and4 exact repeats passed. Keep the
failed planning candidate, its results and three inspected plots intact. This
does not identify a unique cause, but motivates learning from actual altered
commands instead of only feedback-correlated recorded sequences.

New collection uses ONLY the32 fitting episodes in the sealed transition audit,
never validation seeds24/25/32. For each episode use indices25,65,85,140 when
index+10 exists strictly before its recorded first fall. Select eligible starts
before executing proposals. At every start, draw three independent138-component
Rademacher directions using NumPy seed56106 in episode/index order. Collect both
signs at amplitudes.01,.025,.05 respectively, with the same ten-sample sine
envelope as the completed native test. Clip to reachable excitation bounds and
keep original external forces. These directions differ from validation.

At most128 starts ×6 alternatives ×10 decisions=7680 new native decisions,
plus40 baseline engineering replay decisions (first index65 per family).
Full integration state including solver warm starts; first these four baseline
replays must match saved qpos/qvel/act within absolute1e-10. No source actor,
teacher query, optimizer, pose writes after reset or root assistance. Refuse
any warning/nonfinite/extreme-velocity transition and preserve fault evidence.
Finite transitions into a physical fall remain dynamics observations, not
imitation labels. Save controls/forces/native states and aligned foot loads,
clearance/COM/angular momentum, with contact times kept2ms earlier. Admission
requires complete fixed collection, zero invalids and all hashes/splits matching.
CollectionCPU2GiB, runtime600/outer630/AIRA660s,one thread,noCUDA.

Once admitted, fresh ensemble initialization with the same architecture/seeds,
20,000 ensemble iterations /60,000 member updates. Do not resume the rejected
predictor or use engineering weights. Every batch has32 original fit windows
and32 newly collected intervention windows. Mean/variance are from the equal
mixture of those two FITTING distributions only, std floor.01; validation data
never influences normalization. Adam3e-4, gradient-norm clip1, all other predictor
settings unchanged. This changes data coverage and its sampling distribution,
not the motor controller. Version intervention-physical-predictor-v1.

Before production, qualify48 discarded engineering iterations for exact16→32
model/optimizer/RNG restoration, mixture32/32, fresh initialization, validation
exclusion, normalizers and modified-data refusal. Exercise actual zero-update
CLI launch/resume and incomplete-review refusal. Seal code/data/spec hashes.
QualificationCPU3GiB/runtime180/outer210/AIRA240s; launcherCPU2GiB/outer240/AIRA270
with child runtime90s. ProductionCPU2GiB,one thread,noCUDA,
900/960/990/1020s learner/runtime/outer/AIRA. Atomic checkpoints every1024.
Normal deadlines continue only this endpoint with exact verified optimizer/RNG;
failed/signalled runs cannot use that path. Bind a bounded completion watcher.

At the full endpoint re-predict the1791 saved offline validation windows and
the128 already executed native proposals. Do not repeat their physics or train
on any validation state, action or outcome. ALL original offline and native
accuracy/effect/ranking gates stay unchanged. Existing validation has been
opened for method development; this is not a new final test. A pass would need
a separately declared unseen intervention confirmation and contact prediction
before planning. No policy gradient/control experiment is admitted here.

Later deployed learned motor commands must still pass through the fly graph.
Keep both retained controller pins and unopened controller final tests unchanged.
Data root artifacts/dynamics/intervention-data-20261105; fit root
artifacts/dynamics/intervention-predictor-20261105. Check latest progress and
both AIRA sections before work. No sub-agents or concurrent duplicate jobs.
