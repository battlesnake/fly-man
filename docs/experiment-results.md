# Measured walking experiments

**Current articulated result, 31 October:** the retained 300k initializer and its
100-trial matched expansion are recorded in
[the development review](../artifacts/recovery/qualified-imitation-20261031/300k/review.json)
and [progress](progress.md). Calm 16-second survival rose from 3/10 to 9/10;
gentle four-pulse survival from 1/10 to 4/10. These development results follow
supervised continuation with qualified teacher examples; all tested PPO branches
remain rejected. The historical experiments below use their own horizons and
criteria and should not be compared as if they were the same benchmark.

Generated from recorded evaluation artifacts. These are ten development/validation
seeds (100–109), not an untouched final test set. Every row uses the original
three-cycle physical task, the frozen teacher normalizer, deterministic
actions, and no teacher assistance during evaluation. Updates are optimizer
updates; architectures, minibatches, training data and compute differ.

| Controller | Updates | Completed | Mean duration | Action MSE | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| teacher | 0 | 10/10 | 3.52 s | — | [manifest](../artifacts/stage0/teacher-validation/manifest.json) |
| mlp | 5,000 | 6/10 | 2.94 s | 0.00986 | [manifest](../artifacts/stage0/mlp-pilot-headless/manifest.json) |
| mlp | 25,000 | 9/10 | 3.45 s | 0.00548 | [manifest](../artifacts/stage0/mlp-aggregated-headless/manifest.json) |
| graph | 1,000 | 0/10 | 0.35 s | 0.03578 | [manifest](../artifacts/stage0/graph-pilot-headless/manifest.json) |
| graph | 7,000 | 0/10 | 1.02 s | — | [manifest](../artifacts/stage0/graph-longer-compiled/manifest.json) |
| graph | 40,000 | 5/10 | 3.06 s | 0.00874 | [manifest](../artifacts/stage0/graph-compiled-40k-headless/manifest.json) |
| graph | 50,000 | 5/10 | 2.89 s | 0.00785 | [manifest](../artifacts/stage0/graph-dagger-1-headless/manifest.json) |
| graph | 60,000 | 6/10 | 3.32 s | 0.01049 | [manifest](../artifacts/stage0/graph-dagger-2-headless/manifest.json) |
| graph | 70,000 | 7/10 | 3.40 s | 0.01225 | [manifest](../artifacts/stage0/graph-dagger-3-headless/manifest.json) |
| graph | 100,000 | 8/10 | 3.49 s | 0.00899 | [manifest](../artifacts/stage0/graph-continuous-1-short/manifest.json) |
| graph | 120,000 | 8/10 | 3.41 s | 0.00945 | [manifest](../artifacts/stage0/graph-continuous-2-short/manifest.json) |

![Walking validation progress](../artifacts/review/learning-progress.png)

Completion means reaching the 3.52-second reference horizon without crossing
the original joint-tracking threshold. It does not establish disturbance
recovery, free navigation, running, visual perception or full-body gestures.
Action MSE is measured on saved teacher validation states; it is distinct from
closed-loop performance. Missing MSE means no matching full-validation report
was saved for that checkpoint. The teacher and MLP are controls, not fly policies.

See [progress](progress.md), [video review](../artifacts/review/index.html), and
the [graph architecture](graph-pilot.md) for context and limitations.

## Frozen candidate evaluation

The 100,000-update graph was selected using development results before
opening seeds 1000–1019. These fresh seeds sample the same motion/body
reset distribution; this is not a test on new skills or anatomy.

| Condition | Controller | Completed | Mean duration | Evidence |
| --- | --- | ---: | ---: | --- |
| test-long | teacher | 20/20 | 11.70 s | [metrics](../artifacts/stage0/candidate-teacher-test-long/metrics.json) |
| test-long | graph | 14/20 | 10.09 s | [metrics](../artifacts/stage0/candidate-graph-test-long/metrics.json) |
| dev-endurance | teacher | 5/6 | 32.69 s | [metrics](../artifacts/stage0/candidate-teacher-dev-endurance/metrics.json) |
| dev-endurance | graph | 0/6 | 9.62 s | [metrics](../artifacts/stage0/candidate-graph-dev-endurance/metrics.json) |
| dev-push | teacher | 5/6 | 10.91 s | [metrics](../artifacts/stage0/candidate-teacher-dev-push/metrics.json) |
| dev-push | graph | 3/6 | 10.20 s | [metrics](../artifacts/stage0/candidate-graph-dev-push/metrics.json) |

All candidate conditions use observation cycle-frame 1, unchanged world
physics and the original tracking threshold. `test-long` is ten cycles
(11.70 s); `dev-endurance` is thirty cycles (35.12 s at this control timestep); `dev-push` is ten
cycles with a 20 N lateral pelvis force for 0.10 s at time 1 s.
The two development stress tests use seeds 100–105. See the
[predeclared protocol](../artifacts/evaluation/walking-candidate-100k/protocol.json).
No subsequent candidate selection used these fresh-seed results tonight.

## Articulated 700-muscle results, 30 October

The preceding tables describe the older **100-muscle rigid-upper-body model**.
The following results use the articulated full-body model and a fly graph with
**138 independent commands expanded into 700 muscle controls**. Seeds 100–109
are development starts, not an untouched test set. Counts require valid physics
and no physical fall through **11.70 s**, even if pose tracking has already failed.

| Full-body fly controller | Calm | Wind ≤5 N | Right upper-arm jab, 10 N·s | Back shove, 10 N·s |
| --- | ---: | ---: | ---: | ---: |
| Grouped imitation, 250k optimizer updates | **6/10** | **3/10** | **0/10** | **6/10** |
| Same initialization + PPO, interrupted after 40,960 optimized steps | 2/10 | 3/10 | 0/10 | 3/10 |
| Same initialization + conservative PPO, 50k decisions | 2/10 | 2/10 | 0/10 | 2/10 |

The **250k imitation checkpoint remains the baseline**. Its results combine
[first four starts](../artifacts/fullbody/grouped-round2-250k-dev/results.json) and
[six additional starts](../artifacts/fullbody/grouped-round2-250k-extra-dev/results.json).
The [interrupted PPO](../artifacts/fullbody/round2-ppo-40960-dev/results.json) and
[conservative PPO](../artifacts/fullbody/conservative-50k-dev/results.json)
candidates are preserved, not promoted. The interrupted run requested 100k but
did not complete it. The conservative run contains 49,999 valid physical steps
and one separately recorded numerical-failure terminal.

Three of the baseline's ten back-shove trials regain the fixed recovery band
through 11.70 s; three survive without establishing recovery. Across the 28
gentle-push trials (four starts, seven disturbances), no-fall counts are 7, 8 and
9 for these three controllers respectively. Regained-band counts are 2, 2 and 3;
maintained-band counts are 1, 1 and 2. Gentle-push gains alone did not justify the
loss of calm/back-shove performance. See [recovery criteria](recovery-learning.md).

The matched feedback intervention uses seeds selected for valid no-fall **calm**
baselines before examining intervention outcomes. All calm replicas and pre-push
prefixes are bit-identical. The same 10 N·s back shove produces:

| Start | Full fly feedback | Calm torso/arm commands replayed | Calm shoulder/arm commands replayed |
| --- | --- | --- | --- |
| 100 | Fall at 11.14 s | Fall at 3.22 s | Fall at 8.30 s |
| 102 | No fall through 11.70 s; regained band | Fall at 2.92 s | No fall through 11.70 s; recovery not established |
| 103 | No fall through 11.70 s; recovery not established | Fall at 3.66 s | Fall at 11.42 s |

This establishes a **net benefit of learned upper-body feedback** in these
matched trials. The arm subset includes 122 shoulder/arm muscle channels with
mechanical connections to the torso. Other channels retain the same feedback
law and can react differently as the body changes; this does not isolate an
arm-momentum mechanism. Evidence: [torso/arm comparison](../artifacts/fullbody/grouped-250k-upper-replay/comparisons.json)
and [shoulder/arm comparison](../artifacts/fullbody/grouped-250k-arms-replay/comparisons.json).

Extending observation reveals later failure. All eight baseline endurance trials
(four calm, four back-shove) eventually fall. The longest calm run falls at
**34.38 s**; pushed starts 101 and 102 fall at **33.16 s** and **31.18 s**.
Short/long prefixes match exactly, and recordings include another **1.5 s after
the fall**. The teacher reaches 35.12 s without falling in all three tested calm
starts and two of three pushed starts; its third pushed start falls at 20.66 s.
These selected longer examples do not establish continuous walking or reliable
push recovery. No speed/heading-command or visual-navigation skill is claimed.
