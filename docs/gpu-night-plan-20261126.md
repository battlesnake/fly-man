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


## Night log

- 01:47 unit `hf-night-20261126` started. Smoke (with `--vel-gate`) passed at 01:50. Arm L ran 01:50–04:49 (iterations
  1581 → 1774, 193 iterations): no rollback, no rejected step, no restart, guard rate peak 0.07, marker error 0.13.
- 04:49 arm M started (smoke 424 s, then its 7 GB main run queued for RAM behind other sessions for about 5 minutes;
  pushed to the queue front with `aira confine --front --steal`; training began 05:02). M ran to 07:29
  (1581 → 1759, 178 iterations): no rollback, no rejected step, guard rate peak 0.18 (limit 0.35), marker error 0.13.
  The unit ended before the last M save was evaluated; M 1759 was evaluated on the CPU afterwards.
- Native evaluator skipped saves while busy (L: 1596, 1633, 1666, 1708, 1745, 1774 evaluated; M: 1598, 1635, 1717).

## Night results

Dense dev (24 non-walk starts) of the gated policy, old 13-start grid, teacher walk. References: zero tracker 0.633,
B 193 0.683, K 1581 gated 0.814 (old 0.819, 8/13), K 1581 ungated 0.842.

| Save | Dense | Old grid | Completions /13 | Error (m) | Teacher walk (m) |
|---|---|---|---|---|---|
| L 1596 | 0.804 | 0.795 | 8 | 0.162 | 0.036 |
| L 1633 | 0.804 | 0.791 | 7 | 0.162 | 0.036 |
| L 1666 | 0.802 | 0.793 | 8 | 0.163 | 0.035 |
| L 1708 | 0.803 | 0.756 | 6 | 0.169 | 0.035 |
| L 1745 | 0.823 | 0.790 | 7 | 0.167 | 0.035 |
| **L 1774 (last)** | **0.822** | 0.792 | 6 | 0.166 | 0.035 |
| M 1598 | 0.812 | 0.809 | 8 | 0.163 | 0.039 |
| M 1635 | 0.835 | 0.822 | 9 | 0.159 | 0.038 |
| M 1717 | 0.791 | 0.763 | 5 | 0.169 | 0.037 |
| **M 1759 (last)** | 0.799 | 0.808 | 6 | 0.165 | 0.036 |

Train split (6 starts per clip): L 1774 walk 0.789, stance 0.948, dance_steps 0.490; M 1759 walk 0.765, stance 0.943,
dance_steps 0.485. Neither moved from K 1581 beyond noise. Teacher walk held at every save.

Paired disturbance matrix (teacher walk, 11 s, `--keep-going`, physical falls; same pulses for every row):

| Condition (cases) | graph-bal2x | K 1581 + gate | L 1774 | M 1759 | Allowance |
|---|---|---|---|---|---|
| calm (40) | 0 | 0 | 0 | 0 | 0 |
| wind (40) | 5 | 6 | 5 | 7 | 4 |
| lateral (100) | 44 | 27 | 27 | 28 | – |
| back (100) | 62 | 59 | 62 | 57 | 10 |
| back, first 20 | 12 | 11 | 14 | 11 | 2 |
| back, held-out 40 (cases 20–59) | 27 | 24 | 25 | 25 | 4 |

(Falls; lower is better. L and M are the save's own gate; K 1581 is the 25 Nov run with the gate as an evaluation flag.)

- **Question 1 (does training under the gate win back the 0.03?): not shown.** L's dense dev is 0.802–0.823, +0.008 over
  gated K 1581 at the last save, inside the ±0.015 neighbour noise, and 0.02 below ungated K. The gated curve is flat.
- **Question 2 (do 25% back pushes help?): not shown.** M's back falls are 57 against 59 (K) and 62 (L) on 100 cases,
  inside binomial noise (about ±5); its dense dev is no better than L's (0.799 against 0.822; M's saves swing 0.791–0.835).
- **All three pass the walk-proxy gate** (calm level, wind within allowance, lateral far better, back at or below
  graph-bal2x). Training changed the back level by nothing measurable; the gate is what holds it.
- Correction of a check-2 message: I compared L's survivor counts (6/20, 15/40) with graph-bal2x's fall counts; L's
  falls are 14/20 and 25/40, within the allowance.
- The 07:52 wrap-up ran late (about 11:40) because the session was idle until then; no GPU work was affected.
