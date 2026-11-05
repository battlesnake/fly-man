# Bounded whole-body continuation, 1 November 2026

Start checked at 00:30 Europe/Tallinn. Keep the 8 GB overnight GPU cap, existing
7 GB watchdog and 2 GB framework allocator. Stop new experiments at 08:15,
compute by 08:25, report by 08:30. All heavy work runs under bounded AIRA scopes;
no sub-agents, other GPUs or paid compute. Preserve existing artifacts.

The retained initializer is the 300k qualified-data actor recorded in
`configs/retained-controller.json`; its checkpoint and behavior archive hashes
were verified. The previous three PPO branches are rejected, not resume points.

First, freeze the actor and record noise std 0 / 0.001 / 0.005 / 0.02 in its 138
independent commands on **training seeds 500–507**. Use 16-second calm, 0.10× and
1.0× four-pulse trials, plus complete fall aftermath. Share standard-normal draws
across scales/scenarios without sharing the disturbance RNG. This is the same
exploration distribution as PPO; CPU and CUDA random streams need not be identical.
Measure physical reward before fall, survival, stability, numerical failures,
actual pulse impulses and per-pulse recovery/contact timing. Assert unchanged
actor weights. Noise-only successes are not learned recovery.

Choose the learning variant after inspecting this evidence, not before. Keep calm
development gates and stronger diagnostic tiers. Development starts 100–105 and
110–119 are already opened; keep legacy 1000–1019 out of selection and do not open
a fresh final test merely to choose a checkpoint. Every new branch must identify
its retained parent and pass physical development comparison before promotion.

Implemented, but not yet launched, a CPU episodic readout-search alternative.
It evaluates fixed weights for whole 16-second episodes, using the existing
physical/task reward with soft pose style and explicit numerical-failure penalty.
No per-step exploration noise, critic or conventional motor bypass is added.
All 138 independent commands remain eligible, including torso and arms. Only the
readout weights/bias change; graph/encoder parameters must remain bit-identical.

Predeclared pilot: two iterations, six antithetic directions per iteration,
0.001 RMS independent-command radius on the verified parent behavior archive.
Training starts **520–523**, separate acceptance starts **524–527**; all are
training, not development/final-test states. Each set covers calm, 0.1× and 1.0×
four-pulse schedules. Combine signed full-episode return differences and test a
fixed 0.5×/1×/2× update-radius ladder. Keep cumulative parent-anchor drift below
0.005 RMS and 0.05 maximum absolute command difference. Anchor limits alone are
not safety or performance guarantees.

Accept only if paired calm survivors are preserved individually, mean calm return
loses at most 0.5%, no previously valid trial becomes numerically invalid, mean
forward speed remains 0.75–1.25 m/s, stability fraction loses at most two percentage
points in each scenario, and mean forced-trial return improves by at least 1%.
Both training sets must pass. The second set is reused for this pilot and is not
an unbiased holdout. Save all proposals and rejects; evaluate any accepted actor
on the unchanged development gate against the retained 300k parent before promotion.
This measures a bounded derivative-free learning attempt, not established recovery.

If the combined-direction radius ladder fails, allow one fallback per iteration:
the highest-return antithetic sample that already passes every training gate.
Check the same cumulative command bounds and all separate acceptance starts before
accepting it. This fallback is declared before running the pilot; it does not
permit repeated searches against development or final-test results.
