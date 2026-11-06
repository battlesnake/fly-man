# Structured exploration for the task graph actor

7 November 2026, 01:53 Europe/Tallinn. Read-only research and local source
inspection while the fixed CPU task learner runs. No new inference, physics,
optimizer step, Claude consultation or exploration implementation in this review.
The active 100k-transition endpoint and its independent Gaussian stay unchanged.

This is a concrete follow-up to the existing Lattice/DEP-RL literature notes,
not a newly discovered hypothesis. The older
[correlated PPO experiment](../ops/coordinated-exploration-20261102.md) used a
fixed basis from teacher residuals. Its failed weights remain excluded. The
temporal exploration experiments and their completed reviews also stay closed.

## Checked evidence

Lattice perturbs the final latent representation before a linear action map.
The resulting Gaussian covariance includes a latent term propagated through the
output weights and an independent action term. This gives a tractable density;
generic noise inside nonlinear graph propagation would not inherit that formula.
Results vary by task: the paper reports stronger gains on Humanoid and several
manipulation tasks, while some pose tasks favor ordinary noise. Long persistence
also hurt some PPO results. These are reasons to test a mechanism, not evidence
that it will improve this walker.
[Paper, sections 4–6 and appendices](https://papers.nips.cc/paper_files/paper/2023/file/b0ca717599b7ba84d5e4f4c8b1ef6657-Paper-Conference.pdf).

The author code includes both a temporally independent squashed multivariate
Gaussian and state-dependent persistent matrices. Both include the action-space
log density and tanh correction. The SAC adapter explicitly enables gradients
through latent features for the state-dependent variant; simply copying the
distribution class's default would give different gradient semantics.
[Distribution implementation](https://raw.githubusercontent.com/amathislab/lattice/main/src/models/distributions.py),
[SAC adapter](https://raw.githubusercontent.com/amathislab/lattice/main/src/models/sac/policies.py).

DEP-RL's released agent can prefill replay with DEP commands and switch between
DEP and the RL policy. This confirms the already recorded integration problem:
using that controller unchanged would put some executed commands outside the fly
graph. It is not a drop-in implementation for this experiment.
[Author switching code](https://raw.githubusercontent.com/martius-lab/depRL/main/deprl/custom_agents.py).

## Local implications and derivation

`TaskGraphActor.distribution` already exposes a 512-element graph readout and a
linear 138-output decoder before tanh. Both current mean and scale use graph
readout. Thus a future covariance can be defined at that interface without an
observation-to-muscle bypass. Likelihood must remain in 138 group dimensions;
the deterministic expansion to 700 muscles does not create extra independent
probabilities. This is a code-level compatibility observation, not qualification.

One possible spatial-only comparison is our own adaptation, not a reproduction
of Lattice. Let each nonzero decoder row be normalized to form B; let D contain
the existing positive marginal standard deviations. For a fixed 0 < beta < 1,
define C = (1-beta)I + beta B B-transpose and covariance Sigma = D C D.
The diagonal of C is one. Its positive independent term keeps it full rank, and
every pre-tanh marginal matches the independent baseline. Identical Gaussian
marginals also preserve each post-tanh marginal at the same mean. Zero rows need
an explicit limiting definition or refusal; naive row normalization is invalid.
No beta or production trial is declared here.

Matching variance does **not** match SAC's entropy incentive. With the same
marginals, Gaussian entropy changes by one half log(det(C)); the expected tanh
Jacobian term is unchanged. Therefore correlated and independent policies cannot
generally match both entropy and marginal noise. Automatic temperature adaptation
can subsequently change scale. Any experiment must report alpha, log density,
marginal variance, saturation and covariance conditioning; a gain cannot simply
be attributed to spatial coordination if those quantities diverge substantially.

At fresh initialization the decoder has learned no physical synergy. Its row
correlations are not anatomical muscle coordination. A teacher-derived basis
would instead introduce an additional prior and resemble the older experiment.
Neither should be presented as a free benefit of the connectome.

## Decision before another fit

Finish and assess the current fixed endpoint first. If exploration remains a
plausible bottleneck, declare one fresh spatial-only comparison, holding physical
objective, reset schedule, graph wiring, update exposure and native evaluation
fixed. First establish exact full-covariance density/gradient and tanh semantics,
finite conditioning, explicit RNG restoration and measured cost. Use fresh
engineering tensors; never reuse a failed actor. State whether gradients pass
through the covariance's decoder weights. Reuse existing probability tests where
their assumptions actually match, rather than repeating old physical trials.

Temporal persistence is a separate hypothesis. It requires reset/checkpoint
state for the noise process and a clear distinction between behavior history and
the SAC target policy. Do not add it simultaneously or score persistent samples
as though they were independent innovations. Physical 30-second task outcomes,
full falls and source-cluster uncertainty remain the evidence for improvement.
