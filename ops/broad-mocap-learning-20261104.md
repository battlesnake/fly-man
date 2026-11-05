# Fresh broader-exploration motion pilot

The completed quaternion65,536-decision actor is REJECTED (0/14 motions,
median marker error32.81cm versus29.70cm). All32 physical trials/fall tails
and the software-browser gallery are complete. Do not resume that actor.

The current-reference mechanics audit also rejects naive activation fitting as
a teaching source:20/21 fitted-reset holds worsen.30s marker error, most bounded
least-squares fits hit their iteration limit, and prescribed root accelerations
require substantial forces that muscles cannot directly supply. No fitted labels
are admitted. Preserve these imperfect references as soft pretraining guides;
this pilot does not repair their contacts or prove physical feasibility.

Hypothesis: the current stochastic exploration and policy-step scale are too
small to learn distinct movements from the walking interface within65k decisions.
For138 independent Gaussian commands and analytic batch KL<=.02, the permitted
RMS mean change scales with standard deviation; at.04 its bound is roughly
.00068 per command, at.20 roughly.00341. These are distribution-space bounds,
not measured muscle excitation or recovery. Clipping and sigmoid actuation must
be measured explicitly. MuscleMimic also studies exploration spread, but its
action units, target-conditioned policy and sample budgets differ:
[primary paper](https://arxiv.org/html/2603.25544v1).

Fresh fixed endpoint:4,096 warmup updates plus262,144 optimized native decisions,
seed811, Gaussian std.20 instead of.04, otherwise the qualified quaternion
learner/soft motion reward/anchor/update algorithm unchanged. The longer budget
and exploration change are a combined learning-dose hypothesis, not an isolated
causal comparison. No intermediate selection. No guaranteed skill claim from
training return or sampling motion suffixes. Start only from the sealed untrained
quaternion initializer with version metadata changed; never from rejected or
engineering weights. All motor commands remain through the fly graph, actor
inputs stay free of reference/phase/clock, rates remain Uniform(.9,1.1).

Require std-aware checkpoint restore/refusal and actual native128→256 optimizer/
RNG continuation. Exercise the full512-decision actor batch and actual zero-update
launch/deadline resume. Reuse completed body/data/reset/graph checks unchanged.
Record excitation variation/clipping at the two noise scales on training states
as a measurement, not a learned result. Abort on invalid physics/native warnings.

CPU2GiB, bounded segments with learner1620s/runtime1680s/outer1740s/AIRA1800s.
Normal deadlines can resume only this fixed endpoint, exact optimizer/RNG with
fresh physical episodes. Failed actors cannot resume. A completion watcher binds
to each real admitted runtime; no duplicate jobs. No GPU work or final tests.

At the complete endpoint scripts.review_broad_mocap applies the same32-trial
review, requiring12/14 trained-clip completions, no invalids, median marker RMS
<15cm and improvement over initialization. Preserve failures in the gallery.
This gate does not establish long walking, push recovery or transitions. Future
task-only training must explicitly end reference/teacher losses.
