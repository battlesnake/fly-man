# Claude results — 9 November 2026

## 1. Phase-free walking was an under-training problem

The fresh MLP from the completed long imitation diagnostic
(`artifacts/repertoire/imitation-optimization-20261108/segment2/checkpoint.pt`,
262,144 updates, about 31.5M target frames, same data/loss/normalisation family as
the 27 earlier fits) was evaluated **unassisted in native physics** on the unchanged
500-case development matrix (sources 40–49, 30 s horizon, zero teacher calls).

| Condition | MLP 262k: 30 s survivors | mean s | Privileged clock teacher | mean s | Best earlier student (16k updates) mean s |
|---|---|---|---|---|---|
| Calm | **96/100** | 29.35 | 82/100 | 27.98 | 5.43 |
| Wind (≤15 N OU) | 0/100 | 9.86 | 0/100 | 9.75 | 3.41 |
| Lateral jab | **36/100** | 14.49 | 17/100 | 11.39 | 3.70 |
| Back shove | 1/100 | 4.06 | 11/100 | 9.20 | 3.10 |
| Mixed | 0/100 | 4.05 | 0/100 | 4.18 | 3.20 |

Zero numerical invalids. Calm walks hold pelvis height about 0.91 m and cover
about 29.7 m in 30 s (≈1 m/s, the commanded speed). The 27 earlier fits (0/13,500
survivors) used 16,384 updates of 4 windows×32 rows at lr 3e-5; they were
undertrained, not data- or architecture-limited.

Harness check: `scripts/eval_student.py` reproduced 30/30 stored fall times exactly
for an old MLP (calm+lateral) and an old graph student (calm). Report:
`artifacts/claude/eval/mlp262k/report.json`; old-model checks under
`artifacts/claude/eval/harness-check-*`.

Remaining weakness: sustained wind and back shoves. Teacher and MLP wind fall-time
distributions are nearly identical (median 8.5 s), so neither has learned the
lateral stepping needed against a persistent ≤15 N force. That requires
disturbance training (RL fine-tuning), not more imitation of this teacher.

## 2. Phase-resynchronised teacher (preliminary, n=20 per condition)

`human_fly/resync_teacher.py` estimates the gait phase from the body's own joint
pose/velocity each decision and re-anchors horizontal position, so the teacher no
longer chases a clock or an absolute reference position. Same 20 paired cases per
condition (two per source family):

| Condition | Clock teacher | Resync (hard) | Resync (PLL, gain .3) | MLP 262k |
|---|---|---|---|---|
| Calm | 16/20, 28.0 s | 17/20, 28.1 s | 13/20, 25.2 s | 20/20, 30.0 s |
| Wind | 0/20, 10.4 s | 1/20, 14.2 s | 1/20, 10.3 s | 0/20, 10.6 s |
| Lateral | 4/20, 13.5 s | **11/20, 18.4 s** | 6/20, 14.4 s | 7/20, 14.8 s |
| Back | 3/20, 10.0 s | 5/20, 10.8 s | 5/20, 12.9 s | 0/20, 4.0 s |
| Mixed | 0/20 | 0/20 | 0/20 | 0/20 |

The hard-resync teacher is a candidate Markov expert for later student-state
DAgger (its action depends on physical state, not a clock). Not yet used for labels.

## Next

1. Graph and MLP students through the same large-batch trainer (`scripts/train_bc.py`),
   matched settings, then the same 500-case evaluation.
2. Native CPU PPO fine-tuning of the walking student under randomised pushes and
   wind, with an anchor to the imitation policy and calm-retention gating.

## 3. Fly-graph student walks (9 November afternoon)

Same CommonStudent graph architecture as the 27 earlier fits (fixed signed
FlyWire wiring, two compiled hops, 1024 input / 512 output neurons, learned
encoder/decoder and neuron gains/biases; every muscle command goes through the
graph). Trained with `scripts/train_bc.py`: batch 4096, Adam 1e-3 cosine to 1e-5,
on the same 1.28M-row training split. The checkpoint at **22,000 updates** (mid-schedule)
walked **19/20 calm 30 s development cases**, mean 28.6 s, 29.6 m progress, zero
teacher calls (`artifacts/claude/eval/graph-a-22000/report.json`). Validation-subset
loss 0.0049 at 20k updates, 0.0046 at ~26k. The run was stopped at 28,000 updates
(`artifacts/claude/bc/graph-a/checkpoint.pt`, resumable) when the user reported the
desktop locking up; see `ops/gpu-desktop-lockup-20261109.md`. Disturbance
conditions have not been evaluated for the graph yet.

## 4. Disturbance learning so far (negative)

- Native PPO fine-tuning (`scripts/ppo_finetune.py`, 6 CPU workers, about 400
  steps/s): run a (lr 5e-6, sigma 0.05, ramped difficulty) showed no improvement
  in 300k steps; run b (lr 3e-5, sigma 0.08) destroyed calm walking within 230k
  steps (calm falls 1/28 → 31/39). Both were stopped; checkpoints kept under
  `artifacts/claude/ppo/`.
- DAgger round 1 (`scripts/dagger_collect.py`): 154,890 resync-teacher-labelled
  rows from 300 disturbed episodes (`/home/mark/tmp/human-fly/claude/dagger/r1`).
  The teacher itself fell in 15/17 strong-shove episodes, so its labels cannot
  teach shove recovery. Not yet used for a fit.

## 5. Fly-graph student, full matrix (9 November evening, CPU)

The 28,000-update graph checkpoint (`artifacts/claude/bc/graph-a/checkpoint.pt`)
on all 500 development cases, unassisted native physics
(`artifacts/claude/eval/graph-a-28000/report.json`):

| Condition | Graph 28k survivors /100 | mean s | MLP 262k | Clock teacher |
|---|---|---|---|---|
| calm | **86** | 28.0 | 96 | 82 |
| wind | 0 | 9.5 | 0 | 0 |
| lateral | 25 | 12.4 | 36 | 17 |
| back | 1 | 4.0 | 1 | 11 |
| mixed | 0 | 4.0 | 0 | 0 |

Every muscle command passes through the FlyWire graph; it beats the privileged
teacher on calm and lateral. Wind is only an O(15 N) slowly varying push, yet all
three controllers fall after about 10 s: the failure is slow drift off the
walking manifold, not a single knock-down.
