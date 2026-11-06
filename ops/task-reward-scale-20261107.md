# Saved task-reward and discount assessment

Declared 7 November before execution. Read only the52 original engineering
transitions in native-task-recorder-20261107 (case26,case27,physical-terminal),
the completed stochastic-interface report and the CPU SAC check configuration.
No restore-duplicate rows, fall tails, injected fault, validation arrays, model
inference, physics, optimizer or reward-coefficient change. All source hashes and
recorded rewards must verify. Do not rerun the completed recorder or SAC checks.

`scripts.audit_task_reward_scale` recomputes saved physical reward terms exactly,
reports their distributions and terminal cost, and examines discount values
.99/.995/.999 per20ms. Report effective horizon, half-life and weights at1/3/10/30s.
Analytic upright stationary and1m/s states with identical .1 excitations are
surrogates, not achieved equilibrium or demonstrations. Compare their rewards
against saved terminal reward and illustrate entropy offsets at alpha0/.001/.01,
using the actual four initial sampled log probabilities and the declared target
entropy-138. These tiny samples are not a state distribution or general entropy
estimate. A constant-entropy surrogate is a sensitivity check, not an SAC rollout.

Publish report.json and reward-scale.png under
artifacts/verification/task-reward-scale-20261107, refusing existing output.
Inspect the saved plot before recording completion. Findings may motivate a
separately declared production configuration; no fit or automatic sweep follows.
CPU512MiB,oneBLASthread,CUDAhidden,90worker/120AIRA/600queue-plus-execution seconds.
Scratch `/home/mark/tmp/human-fly/task-reward-scale-20261107`. Preserve failures,
pins and unopened final tests. No new GPU qualification is implied.
