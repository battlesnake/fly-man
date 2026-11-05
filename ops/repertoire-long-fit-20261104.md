# Fresh longer reference-free walking fit

The first4,096-update endpoint is completed and rejected:0/6 survive16s, with
falls at2.00–9.02s. It demonstrates forward movement without live reference
queries, not stable walking. Do not resume it or choose its intermediate actors.

Bounded hypothesis: the small initialization fit has not learned the physical
state-to-command mapping closely enough (development command MSE0.00693).
One fresh32,768-update fit tests fitting budget before changing the objective or
claiming reference-free input insufficiency. A lower offline loss alone cannot
support this hypothesis; the same six native16s physical gates must pass.

Start again from dc2af275…, the qualified untrained initializer, with seed411
and fresh optimizers/RNG. Same4,000/1,000 episode-separated states, batch32,
Adam3e-5, equal leg/upper weighting, .01 offline sensory loss, graph-only motors.
`scripts.train_repertoire_walk_long` imports the EXACT qualified `fit_step`;
only the declared fixed endpoint differs. No learning from development rollouts,
new label data or tuning on final tests. Keep original qualification/source pins.
Do not repeat its engineering/data preparation. Physical review uses
`scripts.review_repertoire_walk --expected-steps 32768`.

CPU only,2GiB cap,20-minute AIRA bound and1,000-second learner deadline. Actual
4,096 fit took85.3s; ~11–13minutes is an extrapolation, not a completed result.
An ordinary timeout can resume only this declared endpoint with optimizer/RNG
restoration. If the fixed endpoint fails, do not simply keep extending it; audit
training-state coverage/feedback and consult motion-control methods. New mocap
skills and varied speeds remain separately untrained. Both retained pins stay.
