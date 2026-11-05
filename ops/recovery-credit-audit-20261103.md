# Frozen endpoint audit of delayed recovery credit

Prospective diagnostic, separate from the recovery-prefix physical decision.
It cannot select/promote a model or resume learning. Run only after the fixed
262,144 endpoint's existing review completes, and only if that physical decision
fails and the audit remains relevant. Never interpret the training critic's
explained variance on bootstrapped targets as an independent recovery measure.

## Question

Do the final critic's predictions agree with realized discounted returns over
several seconds of disturbed motion? How strongly do the existing GAE targets
depend on those predictions before a later fall/collapse?

The implementation uses gamma .995, lambda .98 and a .02 s control interval.
An isolated TD residual 8.10 s ahead has direct GAE weight
`(.995*.98)^405 = 0.00003672`; reward discount alone is `.995^405 = .13133`.
This is algebra, not evidence that the critic cannot convey a late failure
earlier. Changing lambda/gamma without measuring value errors is premature.

## Fixed collection

Freeze actor **e5bd9861b001a4f24bd8db0e3c888f54466e5a6415c33b2f48a60ad3f43b8d59**
and its actual saved critic. Collect exactly **8,192 learner decisions** (four
native worlds, 2,048 vector steps), two native workers and two Torch threads.
Use the same qualified 50/50 nominal/recovery-prefix resets, horizon 16 s,
training collapse rule, action covariance/std, action transform and reward.
Use independent fixed collector seed **3721**, command generator **3722**.
No fitting, actor updates, model selection, new evaluation starts or final tests.
Record initialization decisions separately and preserve episode provenance.
Abort on invalid physics or a normal deadline; do not expand collection to
obtain a desired answer. CPU only, AIRA 4 GiB, worker/supervisor/outer bounds
900/960/1,020 s. Preserve a failed/incomplete diagnostic explicitly.

Record per-step reward, pre/next critic value, terminal/truncation/reset masks,
physical time, episode identity and initialization family. Save the arrays and
the complete ended-episode ledger. Compute the existing GAE and lambda=1 targets
on the same unchanged trajectories; do not pass either into an optimizer.

## Interpretation and checks

For episodes with an observed true fall/training-collapse terminal, independently
sum rewards backward with gamma .995 and zero terminal value. Verify lambda=1
returns against that sum, including all reset boundaries. Exclude truncations,
unfinished episodes and any invalid transitions from terminal-return comparisons.
Keep bootstrapped horizon targets separately labeled. Report the count in each
group; a lack of failures is not permission for extra collection.

Report value-minus-realized-return mean/RMSE and target differences by recovery
initialization and by time before termination, including the >2 s region. These
are noisy single-trajectory samples of expected value; their squared errors also
contain return variance. Sign differences between GAE estimates do not prove an
action was good/bad, and this diagnostic cannot establish the cause of #111.
Use the findings to choose a separately declared next hypothesis if justified.
No new learning algorithm or reward change is authorized by this specification.
