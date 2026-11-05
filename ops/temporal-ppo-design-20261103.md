# Conditional temporal PPO: integration design, not an active learning run

**Implementation status, 3 November 03:34:** `--temporal-rho` now implements this
opt-in path, with an engineering-only collection snapshot flag. It is unverified
until `scripts.qualify_temporal_ppo` passes its actual 512→768 update/restore and
recorded-context audit. No temporally correlated learning endpoint has started.
The 24-run frozen probe completed with zero invalid physics: independent noise
gave 4/4 calm and 2/4 jab survivors, temporal noise 3/4 and 1/4. This is not
evidence that temporal noise is better; the proposed learning question is whether
the optimizer can use coherent perturbations more effectively. Full physical
audit and selected replay export are queued separately.

The always-active 262k native endpoint is rejected: calm improves 5/6→6/6 but
tiny-disturbance survival falls 5/6→4/6 versus the supervised initializer.
Keep its recordings and do not resume it. The frozen exploration diagnostic in
`temporal-exploration-probe-20261103.md` is the next actual job; inspect its
physical effect before implementing or launching this learning hypothesis.

## Conditional policy and collection

Use the existing fixed spatial covariance C and a separately configured rho=.9.
At an ordinary step, the sampled raw 138-vector has conditional mean
`mu_theta(s_t) + rho*(raw_(t-1) - mu_theta(s_(t-1)))` and covariance
`(1-rho²)*C`. At an episode/history reset, use mean `mu_theta(s_t)` and covariance
C. Store previous actor observations, previous **raw pre-clipping** commands,
reset flags and old previous means with each transition. Recompute current and
previous means under proposed actor weights for both log probabilities and KL.
The isolated distribution already tests its conditional density and gradients
against an explicit joint Gaussian; that alone is not a collector test.

All deterministic evaluation remains the graph mean, without persistent noise.
Do not attach an AR motor filter to evaluation or label noisy frozen rollouts as
learned recovery. All actor mean commands remain outputs of the fly graph.

## Explicit boundary rule

A prospective simple rule is to reset exploration history at every rollout
boundary and every actual episode reset. This produces a fresh stationary draw,
not an artificial reset of the physical body. It avoids carrying an old actor's
noise centering across optimizer updates. Record it in the training manifest.

The next-value bootstrap on the last transition of a rollout must use this
fresh-history state; ordinary next states use the just-executed command/history.
For terminated episodes suppress bootstrap. For a time-limit truncation, score
the hypothetical continuing physical state before the actual environment reset,
with the appropriate rollout-boundary flag. Reset history for the real new
episode only after storing that transition. Keep these distinctions explicit.

The critic can receive the existing 3,637 values plus previous command residual
divided by .02 (138), a fresh-history flag (1), and fractional time remaining
until the next history reset at the rollout boundary (1): **3,777 inputs**.
Fresh histories have zero residual. Collected critic features describe the
fixed behavior policy of that rollout; actor optimization does not backpropagate
through or silently recompute stored critic targets. This is an approximation
with a learned value function, not a proof of full physical observability.

## Qualification before a declared endpoint

- Verify reset isolation, exact raw-command reconstruction from observations,
  correct time-limit/terminal/rollout-boundary next-value contexts, and correct
  log probabilities after shuffled minibatching. Test gradients through both
  graph means, not just the current observation.
- Compare rho=0 action sampling/RNG/log probabilities with the existing path.
  Do not claim identical optimizer updates with a different critic architecture.
- Run a small actual native PPO prefix/continuation, with one injected training
  collapse, exact optimizer/RNG/frozen-weight checks and explicit fresh physical
  episodes on resume. Engineering actors remain unselectable.
- Hash code, covariance, zero-branch initializer, configuration and qualification
  evidence. Reject incompatible resumes. Keep current time/VRAM limits and
  bounded jobs; this native implementation need not allocate GPU memory.

If physical and collector evidence support the method, declare one fresh fixed
endpoint initialized from the qualified **zero stability conversion of the
supervised readout**, not the rejected 262k actor. Keep the existing physical
calm/recovery gates, weak action prior, force curriculum, graph architecture and
reward so temporal exploration is the principal learning change. Critic history
is a necessary accompanying change, not an isolated temporal-only ablation.
No such endpoint is active or implied by this design document.
