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
