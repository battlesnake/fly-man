# Load-transition error concentration before a loss change

The broader-state predictor is fully reviewed and rejected. Its initial-support
diagnostic completed all 792 forward solves, with no integration/learning.
Numerical checks passed, but initial reactions did not beat geometric overlap
for the first 18 ms label (balanced accuracy .9116 versus .9237). The declared
feature-support gate failed. Do not add those features or repeat that diagnostic.

Next question: does the current frame-average auxiliary BCE under-emphasize
the relatively few loading/unloading transitions? This is a hypothesis about
loss allocation, not a causal conclusion or permission to alter labels/gates.
Inspect saved predictions and expanded fitting labels only. No model inference,
forward solve, integration, optimizer, teacher or actor.

Use all 4,584 measured fitting-label windows (3,048 old plus 1,536 new), keeping
the 7,269 missing original windows masked. A transition is a change in the
binary 10%-body-weight load label between two adjacent recorded samples.
Both loading and unloading count. The first sample is left-censored and has no
transition label. Report frequency by direction and compare predictor state
error on transition versus non-transition frames in the saved 128 native
development predictions, pooled and by stratum. These development cases are
already opened; no new holdout or native outcome is exposed.

A new transition-weighted loss trial is supported if there are at least100
fitting transitions, their fraction of eligible labelled sample pairs lies in
[.01,.20], native transition-frame state error is at least .20 and at least
twice the non-transition-frame error. Fix these thresholds before computation.
Failure means do not launch this proposed loss trial. A pass only motivates a
fresh separately declared/qualified fit, never a rejected-model continuation.

Prospective single-change trial if supported: same data, architecture, seeds,
optimizer, physical MSE and fixed20k ensemble/60k member updates. Auxiliary
BCE stays at global .1, but valid transition frames receive weight4, other valid
frames weight1, normalized by the sum of valid weights. Both adjacent labels
must be present; first frames have weight1. Missing labels never become unloaded
or transitions. No new head, feature, prediction threshold or relaxed gate.
Fresh weights only, all original motion and load acceptance gates unchanged.
This may improve event sensitivity or worsen other forecasts; measure both.

Audit CPU-only256MiB, runtime90/outer120/AIRA150 seconds. Save report, arrays
and a transition-error plot in artifacts/verification/transition-load-20261105.
Also re-render the completed initial-support plot from saved arrays only, using
readable millinewton units for its tiny errors; preserve original image as v1.
No repeated initial-support solves. Both retained motor pins/final tests preserved.
