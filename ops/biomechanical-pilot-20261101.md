# Bounded biomechanics learning pilot

Authorized by the user's 1 November request to continue training now. Preserve
the retained 300k checkpoint and unopened final tests. Daytime GPU uses 5/10 ms
synchronized pacing; overnight jobs use the existing unpaced 8 GB guard.

The new aligned sampler is verified against native integration on training seed
400, with bit-identical integration and policy caches. Contact forces remain at
their explicit last-solver timestamp. A nonzero momentum residual is recorded;
this does not establish exact impulse accounting. Do not use that residual as a
reward or call the force balance exact.

Two bounded learning hypotheses:

1. New physically successful teacher recoveries can supply missing disturbance
   states. Collect seeds 440–443, calm and four directions of matched 10 N·s
   short/long pulses, plus a 20 N·s sustained back shove. Require no fall or invalid
   transition through 16 s and at least 2 s final stability in both measurement
   versions. Preserve rejected examples and complete falls. If fewer than three
   distinct starts or 2,400 rows qualify, do not run a data-continuation branch.
   If it qualifies, run one fixed 10,000-update continuation from 300k to 310k,
   learning rate 1e-5, batch 32, retaining all earlier datasets and adding the new
   qualified archive. Preserve initializer actions on its separate calm archive
   with a 10× MSE/activation-MSE term using the same equal-group weighting.
   Save each 1,000 updates for safety, but evaluate only the declared 310k endpoint.
   Compare physical gates to 300k; lower imitation error is insufficient.
2. A privileged centroidal critic plus a versioned physical objective can learn
   more useful gradients than the previous proprioception-only critic and
   saturating velocity reward. Actor observations and graph path are unchanged.
   Use a fixed net-angular-momentum soft envelope of 10 kg m²/s, no individual
   arm/trunk momentum penalty, softer effort/action-rate/style costs, and a
   Huber velocity-error cost. Contact/support/commanded-braking features inform
   the critic; no static support-polygon constraint or stopping target is imposed
   on walking. This combined pilot cannot isolate which change causes an effect.

Run the complete CPU suite, matched native transition check and 128-step PPO
smoke before GPU work. Calibrate reported feature/reward ranges on training starts.
For the first GPU candidate, use 24,576 steps, 1,024-step rollout, 64 batch,
three epochs, 8 critic-only warmup updates, std 0.01, actor learning rate 1e-6,
all graph interface parameters trainable, KL target 0.03, behavior-anchor weight
1 at command std 0.01, 50% calm, 16 s horizon, gamma .995, GAE .98 and value reward
scale .02. Use the retained 300k behavior archive, no teacher action anchor.
Training disturbance configuration is the existing gentle multi-push curriculum,
not a claim of exposure to or recovery from very strong shoves. Maximum 3 rejected
numerical transitions, generalized speed envelope 1000. Fixed endpoint only;
intermediate safety checkpoints are not a post-hoc selection menu.

Training-only scale check from the four new calm teacher starts: 3,066 upright,
pre-fall frames have net-L median 3.44 and 95th percentile 8.00 kg m²/s;
1.14% exceed 10. This supports the declared envelope as a loose initial scale,
not a learned or universal stability threshold. The maximum is 28.37, including
destabilization before a fall. No development data set these scales.

Evaluate the endpoint on unchanged calm/tiny-push development seeds 100–105.
Compare against the retained 300k results, not the older 250k gate. If calm
regresses, reject and investigate; do not extend that actor. If it passes, compare
the wider existing five scenarios on 110–119 before any promotion, then explicit
short/long impulse and repeated-strong diagnostics. Save recovery classifications,
loaded-foot timing and complete fall replays. Survival alone is insufficient.

Useful next research tests after this pilot depend on its evidence: supervised
correction on newly qualified data, richer balance input through the fly graph,
or temporally structured muscle exploration. Do not assume that increasing PPO
steps will fix a deficient observation, exploration or demonstration distribution.
