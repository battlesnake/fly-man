# Read-only optimizer exposure audit

The longer-credit endpoint is still training. Leave its parameters, learning
settings and evaluation gates unchanged. This audit reads only three completed,
rejected endpoints: native-stability, temporal-stability and prefix-stability
dated 3 November. It does not load actors, simulate, optimize or select models.

Question: how much of each collected rollout actually reaches an actor gradient
update before the existing exact Gaussian KL stopping rule fires? PPO supports
multiple passes over a rollout, but the configured epoch count is an upper bound,
not evidence that all those passes occurred. The current implementation already
uses analytic fixed-covariance mean-shift KL, not the sampled approximate KL.

Verify all segment results, matching configurations, unique contiguous update
numbers and endpoint hashes. Count accepted actor minibatches, update sample
visits, warmup exclusions and early stops. With the existing independently
permuted epochs, minibatches within the first epoch are disjoint. Thus when the
stop happens before one full epoch, its fraction of unique rollout rows used by
the actor is known. Later epochs reuse rows; report sample visits separately.
Critic fitting uses every row for all declared epochs, so unused actor rows are
not wholly unused training data. Initialization replay is not learner data.

Save counts, provenance and a standalone plot. No causal claim follows from
low actor coverage: the stop may correctly prevent a harmful policy change.
Do not increase the KL limit or extend a rejected endpoint based on this audit.
If the active experiment fails, a separately declared gradient-noise diagnostic
could compare full-rollout and minibatch directions before changing optimizer
batching or learning rate. That diagnostic is not launched by this document.
