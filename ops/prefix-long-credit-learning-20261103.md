# Fixed longer-credit experiment on the qualified recovery curriculum

Declared before this method's engineering qualification or selectable learning.
The previous recovery-prefix endpoint e5bd9861… failed native validity and remains
rejected. No weights, optimizer or critic from it initialize this experiment.

## Evidence and single changed hypothesis

The frozen 8,192-decision diagnostic completed its collection. Its ten observed
fall/collapse episodes contain 3,071 terminal-return samples. At 2–4 s before
termination, existing GAE targets exceed realized returns by .424 scaled reward
units on average; at 4–8 s, .218. The corresponding unnormalized advantage signs
differ from lambda=1 in 148/987 and 235/912 pairs with magnitudes above .01.
These correlated, terminal-conditioned samples include return variance and do
not prove critic bias or that lambda=1 improves control. Original JSON-write
failure and the analysis-only repair are preserved. No physics was repeated.

Test **GAE lambda 1.0 instead of .98**, including the targets supplied to the
critic. Gamma remains .995. This uses the observed discounted reward sequence
through each collected episode segment, bootstrapping genuine horizon/rollout
truncations and never true terminals. It can increase variance. Do not alter
reward scales/terms, actor interface, exploration covariance, discount, learning
rates, initialization distribution or physical acceptance alongside this change.

## Prerequisites and implementation

Use explicit opt-in `--long-credit` with trainer identity
`native-prefix-long-credit-ppo-v1`; record lambda in configuration and refuse
incompatible resumes. Legacy branches keep lambda .98 and existing behavior.
Record engineering-only actual rollout targets and compare them to independent
backward discounted sums, including an actual injected physical training collapse,
a separately labeled artificial time-limit truncation, episode resets and the
rollout boundary. The synthetic truncation is an engineering event, not a
physical recovery outcome. Verify positive actor updates, frozen old parameters,
checkpoint reload and actual 512→768 optimizer/RNG/counter continuation.
Engineering actors are unselectable and cannot initialize learning.

## Fixed learning endpoint

Fresh zero continuous graph readout
`artifacts/verification/stability-actor-20261103/initializer.pt`, SHA256
`c666d941117e0392bc22216900f81b82dd0a70694be67fb34ab3e06bedfc5d43`.
Only its 70,656 stability-decoder weights train; all old gait/impact weights stay
frozen. One **262,144 optimized-decision** endpoint, no intermediate selection.
Root `artifacts/recovery/prefix-long-credit-20261103`.

Keep four native worlds, two environment workers/two Torch threads, rollout
1,024, batch 128, three epochs, two critic-only warmups, horizon 16 s, seed 2711,
actor lr 3e-6, critic lr 3e-4, command std .02, gamma .995, reward scale .02 and
KL threshold .03. Use the same qualified spatial covariance cb688218…, prefix
bank 71380003…, 50/50 nominal/recovery resets, soft per-command action prior,
training collapse rule, numerical-terminal limit three and strict clock/overflow
refusal. No additional clearance reward or direct motor bypass.

CPU only, AIRA 4 GiB host cap. Bound trainer/supervisor/outer scope to
5,100/5,160/5,220 s per segment, shortened to any applicable overnight cutoff.
The preceding endpoint took about 104 minutes of summed trainer time; observed
segment rates varied 30.5–94 optimized decisions/s, so no finish-time guarantee.
A valid deadline may continue only the same fixed target with exact optimizer/RNG
restoration and fresh physical episodes. Never resume a failed/rejected actor.
Keep replay initialization transitions separate from optimized learner decisions.

## Unchanged physical decision

Use the same twelve-trial admission against 80bff…, then only if admitted the
same fifty-trial expansion and nearby-state checks. Exact teacher trajectories
are not required; valid physical walking/task progress and recovery are.
If those gates pass, apply the same additional 30-second calm/back tests on
110–119: no fewer than 7/10 calm and 6/10 back survivors, at least 5/10 calm and
4/10 back survivors with final stable tail ≥2 s, zero invalid physics and mean
forward task speed [.75,1.25] m/s. Reuse verified reference recordings.
Export gains and regressions with full available fall aftermath. Preserve final
tests and both controller pins. Passing development checks is not general robust
large-impulse recovery. If this endpoint fails, preserve it and investigate the
actual evidence instead of extending it or choosing an intermediate.
