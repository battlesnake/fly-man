# Conditional teaching-data stability fit

This is a prospective fixed endpoint, **not started**. It depends on completion
of the four-case local search and its independent native recording/replay audit.
Do not train on engineering fixtures, invalid proposals or a partly completed
search. This tests whether physically qualified recovery examples help the
existing graph interface; it does not change the active search or revive either
rejected PPO actor.

## Data admission

Use only the completed search's objective-selected winner for each declared
training case. A winner must pass independent force/action/state replay checks,
survive all 16 s and finish with the predeclared two continuous stable seconds.
Require at least **two nonzero qualified plans on two distinct starting seeds**,
at least **two cases improved from an unqualified unchanged control into a
qualified teaching example**, and qualified winners covering **both force signs**.
A zero-plan qualified winner may supply a preservation example. If these
conditions fail, do not launch this learning endpoint; investigate coverage.

The search knew each force case and its future outcome. The student must map
current body observations to commands; it receives neither plan coefficients
nor future forces. Preserve all failed search proposals and the data admission
decision. No development/final-test observations become fitting rows.

## Existing architecture, new teaching data

Start from the qualified **zero continuous graph readout** initializer SHA256
`c666d941117e0392bc22216900f81b82dd0a70694be67fb34ab3e06bedfc5d43`.
Freeze every old weight, including the earlier supervised impact readout. Fit
only the existing 70,656 `stability_decoder` parameters, with the unchanged
`graph-stability-readout-v1` route and 3,602-observation interface. All deployed
motor commands continue through the fixed fly graph. No new motor-output
parameterization, explicit momentum inputs or hand-coded controller is added.

Use four equally weighted fitting sources, 16 rows each per update:

1. Qualified winner intervention rows, 1.4 ≤ t < 3.6 s, with actual bounded
   searched commands as targets, balanced across admitted cases.
2. The same winners' unassisted continuation rows, 3.6 ≤ t < 16 s, with their
   recorded commands, balanced across admitted cases.
3. The existing 3,606-row calm behavior archive, targeted to the qualified
   supervised initializer's commands with zero force cue.
4. The existing **training-only** correction/impulse observation rows (1,126
   rows), targeted to that initializer's commands with their recorded load cue.
   Do not fit the archive's separate checking rows.

This permits calm changes under a soft preservation objective; the final
physical gates decide whether those changes are useful. Exact teacher pose or
exact calm identity is not the objective. The new data covers moderate 6 Ns
jabs on only two starts; strong recovery and generalization remain unproven.

## Fixed fit and engineering qualification

One endpoint of **4,096 Adam updates**, lr 1e-5, gradient clip 1, mean squared
command error scaled by .05, CPU seed 2711034/private sampling seed 2711035.
No intermediate native selection or hyperparameter tuning. This pilot executes
the full compiled graph during fitting as well as inference; it does not add a
feature cache or change arithmetic shapes to accelerate optimization.

Verify the dataset's recorded observation/action/force alignment, initializer
hash and original zero-branch parity. Verify actual 10→20 update optimizer/RNG
continuation against an uninterrupted 20-update engineering run, frozen weights,
nonzero adaptive changes, and checkpoint reload at ordinary and active cues.
Engineering actors are unselectable. Pin data/source hashes and retain periodic
checkpoints. A normally bounded continuation may finish the same endpoint;
failed candidates cannot be resumed.

## Physical decision

Use the same initial 12-trial stability admission against the qualified
supervised initializer as the preceding native stability experiments, then the
same gated 50-trial expansion and nearby-state diagnostic if admitted. Report
legacy original-300k comparisons separately. Strong-recovery gains must be
additional to the initializer; no controller is promoted from lower fit loss.
Keep all final-test seeds untouched. Export successes and full falls and verify
contact timing before any quick-step claim.

Run only after qualification, under a bounded AIRA CPU supervisor (4 GiB host
cap), no GPU. Stop by the overnight shutdown deadline. If rejected, preserve the
endpoint and analyze its physical/data coverage rather than selecting an earlier
checkpoint or relaxing the declared criteria.

## Fixed-endpoint diagnostic, added 3 November evening

After the completed endpoint's physical review, `scripts.check_planner_reproduction`
will record its own feedback on all four original search cases, including the
fourth unqualified plan that supplied no fitting rows. Compare final survival
and sustained stability with the searched trajectories; measure action error on
the recorded teaching states separately from state divergence during the new
rollouts. This diagnostic cannot promote a rejected endpoint, select an earlier
checkpoint or establish generalization. It leaves the fixed fit and gates above
unchanged. The user's new toe-catching and delayed-failure observations motivate
inspecting collision-free swing and later settling in future experiments.
