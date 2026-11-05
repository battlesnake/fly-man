# Temporal exploration: qualification and frozen diagnostic only

The active native stability endpoint is unchanged. This separate hypothesis
concerns whether step-independent command noise produces useful physical
exploration. All learned motor means still pass through the fly graph.

`human_fly.autoregressive_exploration` implements a fixed-covariance AR(1)
conditional Gaussian. A reset starts with covariance C; subsequent innovations
have covariance (1-rho²)C and conditional mean
`mu(s) + rho * (previous_raw - mu(previous_state))`.
Both means require current proposed parameters when scoring learning updates.
This follows the history-conditioned approach in
[Korenkevych et al.](https://arxiv.org/html/1903.11524); the fixed full covariance
and first-order restriction are our adaptation, not a reproduction of its runs.

Five CPU mathematical tests passed on 3 November: rho=0 exact independent-sampler
and RNG parity; conditional likelihood product and gradients equal an explicit
joint Gaussian; per-world reset isolation and RNG restoration; stationary
covariance/lag and analytic KL; invalid parameter refusal. AIRA bounded the job
to 120 s/2 GiB, with CUDA hidden. Actual 1.761 s wall, 207,756 KiB peak RSS,
0.312 s in tests. These tests do not qualify a training collector.

Next, a frozen physical diagnostic may compare no exploration, the existing
spatial covariance with fresh noise every 20 ms, and rho=.9 at the same marginal
covariance. Use qualified supervised readout SHA256
`80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18`,
training starts 760–763, calm and a 50 N world −Y right-upper-arm jab lasting .12 s
from 1.4 s, 16 s horizon with full falls. Use matched noise RNG seeds across the
two stochastic branches. No optimization, candidate selection or final tests.
Record raw command noise, activation changes, actual motion, step contacts and
angular momentum; report changed exploration separately from recovery success.

Before any learning use, the collector must define and qualify episode/history
resets, raw pre-clipping action storage, critic history, conditional PPO
likelihoods and KL, checkpoint restoration, and optimizer boundaries. One
possible boundary rule is a fresh stationary draw at each new rollout, explicitly
accounted for in next-value bootstrapping and the critic's history/phase inputs.
It is not implemented, and passing only the distribution tests does not qualify
a temporally correlated PPO endpoint. Declare a complete bounded learning
experiment after its physical diagnostic and the current stability review.
