# GPU night plan: 26 November 2026, from ~02:00 (window 01:00–08:00 Europe/Tallinn)

## Question

K 1581 with the velocity gate passes the disturbance matrix on the walk proxy (back 59/100 falls against 62 for
graph-bal2x; lateral 27 against 44; wind 6 against 5; calm 0/0; first 20 and held-out back cases 11/20 and 24/40) at a
cost of 0.03 dense dev (0.842 → 0.814), and the ungated score has plateaued at 0.84–0.85 (`gpu-night-plan-20261125.md`).
The gate is an evaluation flag. Two questions:

1. If the gate is part of the training loop (the actor and critic only ever see the gated reference), does the policy
   win back the 0.03 the gate costs, and keep its back-push level?
2. Does adding review-strength back pushes to the episodes (25%) help once the gate takes the reference out of the
   back push, i.e. does the base network get a chance to learn the push response with the tracker in the loop?

## Change

`gpu_tracker --vel-gate LO,HI,HOLD` (default off): the reference input is multiplied by
clip((HI − ‖reference-error velocity‖)/(HI − LO), 0, 1), kept at its lowest value of the last HOLD ticks, per world,
reset with the episode. It is stored in each tracker save (`vel_gate`); `eval_tracker` applies a save's own gate by
default (`--no-saved-gate` to ignore it), so the night evaluator scores the gated policy. Same function as the
`eval_tracker --gate-on vel` diagnostic of 24 Nov. CPU smoke: three iterations from K 1581, clean.

## Arms (both from K 1581, `night-20261125/K/main-t1/ppo.pt`: policy, critic, Adam; σ 0.35)

| Arm | Until | Flags |
|---|---|---|
| L | 04:50 | `--full-batch-update --walk-start-share 0.035 --vel-gate 0.6,1.0,100` |
| M | 07:30 | `--full-batch-update --walk-start-share 0.035 --vel-gate 0.6,1.0,100 --back-push-share 0.25` |

Tripwire loosened for both as on 22 Nov (`--guard-rate 0.35 --rollback-rate 0.30`; the calm teacher-walk check per save
still decides "held").

## Decision metrics

Dense dev of the gated policy at matched iteration (K 1581 gated: 0.814; ungated 0.842), the old-grid bar, teacher walk;
afterwards on CPU the back condition (first 20 and held-out 40 cases) and the paired matrix, against graph-bal2x
(back 12/20 and 27/40 falls).

## Launch

Unit `hf-night-20261126`, 26 Nov 01:47 (inside the window, starts at once), `RuntimeMaxSec` 23400 (ends 08:17 at the
latest). Review of the trainer change by two independent reviewers found one blocker (the first tick's gate value was
missing from the training history, so ticks 1–99 of an episode differed slightly from the evaluation), fixed before launch;
`vel_gate` is also stored in `ppo.pt` now. Checks 02:13, 04:57, wrap-up 07:52.

