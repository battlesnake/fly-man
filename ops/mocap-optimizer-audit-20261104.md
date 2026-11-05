# Separate optimizer/clearance audit; not a learning endpoint

The first seven-motion PPO pilot is running unchanged. Its logged sampled
post-update KL estimates exceed the0.03 early-stop threshold, especially early
(up to441.97 averaged over minibatch checks in the first1,536 decisions). This
shows the existing early-stop check can halt subsequent updates after one large
step; it does not roll that step back. It is not evidence of physical success
or grounds to select a different intermediate actor.

PPO clipping does not itself enforce a hard policy-distance constraint;
[the original paper](https://arxiv.org/abs/1707.06347) and
[Spinning Up's explanation](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
distinguish the surrogate objective from distance control. Before declaring any
follow-on endpoint, test a post-update analytic fixed-Gaussian KL bound over the
whole collected batch, with smaller step retries and full optimizer rollback.
The implementation in human_fly/bounded_update.py is independent and NOT active
in v1. Unit tests deliberately provoke oversized steps, full rejection and
exceptions. They cannot establish physical recovery or trajectory improvement.
Any later integration needs actual graph/native optimizer qualification and a
fresh fixed endpoint; never resume a rejected v1 actor with a changed method.

An independent offline reference-gap audit summarizes saved sole clearance.
Two feet geometrically above the floor is not a contact/load measurement, and
flight can be appropriate for a motion. This audit must not modify active
references or force fictitious support. It helps identify whether a later
retargeting hypothesis needs source contact annotations.
