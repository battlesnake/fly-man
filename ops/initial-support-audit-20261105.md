# Initial foot-support diagnostic before another predictor fit

The broader-state endpoint c8741afb… is complete and rejected. Native calm/noise
heel medians improved to 1.58/1.33 cm, while post-pulse median/p90 remain
3.34/8.10 cm. Ranking .810 and 31/40 confirmation pass; load-onset F1 .645 fails.
Adding states did not solve support timing. No rejected model is resumed.

Test a specific representation hypothesis before another fit: explicit initial
foot reactions may make current support easier to represent than inferring it
from joint state and foot geometry. This is a deterministic feature computed
from known physical state, not a new measurement or a learned recovery policy.
It uses the simulator's contact solver as an analytic feature; disclose that
computation and its cost. No predictor or graph optimizer in this diagnostic.

MuJoCo documents that `mj_forward` evaluates forward dynamics without time
integration. Warm-start acceleration can affect the numerical solution when a
solver terminates early, so compare inherited versus zero warm starts rather
than assuming equivalence. Sources:
[forward dynamics](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward),
[warm starts](https://mujoco.readthedocs.io/en/stable/computation/index.html#warmstart-acceleration).
These API facts motivate the test; they do not establish local accuracy.

Use exactly the 256 already declared fitting starts in state-data-20261105,
variant 0 per start, preserving source order/hashes. No validation/final starts,
new integration, repeated native trajectories, actor, teacher or optimizer.
For each start compare three forward-only evaluations: saved integration state
with inherited warm start; fresh data with exact qpos/qvel/act and zero warm start;
fresh data with qpos/qvel/act cast through float32 and zero warm start. Set the
known first external force/body in all three; clear other applied forces. Current
700 controls are copied only in the inherited reference. The proposed feature
uses zero controls; the body's current activation state supplies muscle forces.
No candidate future command or state enters the feature.

Use a private MjData and unmodified pinned model. Verify time, qpos/qvel/act do
not change, no warning/nonfinite result, and qfrc_applied is zero. Record solver
iterations, ground contacts and two foot normal-force sums. Compute geometric
overlap using the actual enabled foot capsules. For 12 evenly spaced starts,
repeat the fresh computation exactly and translate root XY by (4,-3) m to check
plane invariance (absolute load difference <= 1e-4 N). Preserve failures.

Engineering admission requires p95 force difference <= 1% body weight and >=99%
agreement of the 10%-body-weight load class for both inherited-vs-fresh and
fresh64-vs-fresh32 comparisons, plus the invariance/finite checks. Report any
solver iteration-limit hits; feature admission additionally requires zero hits.
These are new feature checks, not relaxed predictor or physical gates.

Compare the fresh32 initial load class at t=0 with the saved first measured
load label at t=18 ms. Report each source family, pooled balanced accuracy/F1,
and geometric-overlap and majority baselines. A future initial-support feature
experiment is supported only if pooled balanced accuracy >=.85 and exceeds the
geometric baseline by >=.03, as well as engineering admission. Even a supported
feature needs separate cache/optimizer qualification and a fresh declared endpoint;
no training is authorized by an inferred performance pass alone. Existing user
continuing-work authorization permits declaring that next bounded experiment.
This tests near-initial support information, not 200 ms forecast or recovery.

CPU only, 1 GiB, runtime120/outer150/AIRA180 seconds, one BLAS thread. Exactly
768 primary forward solves plus 24 repeat/translation solves; zero integration
decisions. Expected a few seconds is an estimate, not measured throughput.
Save report, arrays, source hashes and a support-comparison plot under
artifacts/verification/initial-support-20261105. No sub-agents. Keep both retained
motor pins, failed endpoints and unopened final tests unchanged.
