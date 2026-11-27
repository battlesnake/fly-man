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
teacher on calm and lateral. Wind is a slowly varying push of at most 15 N (mean
|F| per axis before the fall only 3.7 N), yet all three controllers fall, after
about 10 s on average. Measured on the graph's 100 wind cases: fall times are
broad (10/50/90th percentiles 4.6/8.7/15.5 s); 3 s before the fall heading
error is 10 degrees and lateral COM offset 0.24 m (calm at 9.5 s: 3.4 degrees,
0.11 m), and most of the divergence happens in the final second. This reads as a
raised per-step stumble hazard under small perturbations with mild drift, not a
systematic heading drift, so heading feedback alone is unlikely to fix wind.

## 6. Physics-verified recovery search (9–10 November, CPU) — negative for learning

`scripts/recovery_search.py` runs the deterministic student on training-source
episodes (`ppo_finetune.episode_spec`, difficulty 1.0) until it falls, restores
the exact saved simulator state at branch points before the fall (clamped to the
latest push onset), and runs a cross-entropy search over temporally correlated
noise in the 138-group pre-tanh command (16 samples x 3 iterations, 1 s window).
Surviving branches become labels. Snapshot/restore replays a fall bit-exactly.

On the graph 28k student (160 episodes, `/home/mark/tmp/human-fly/claude/rs/graph-r1`):
90/196 falls rescued, 4,500 rows; with rescues every wind episode and 16/43 jab
episodes reach the 15 s horizon; 0/33 long shoves are rescued.

But the rescues do not teach a recovery policy. Replaying the same 160 episodes
deterministically (`scripts/replay_episodes.py`, falls per kind):

| Student | MSE to rescue labels | calm /35 | jab /43 | shove /33 | wind /49 |
|---|---|---|---|---|---|
| graph 28k | 0.0189 | 4 | 41 | 33 | 28 |
| + 8% rescue rows, lr 3e-5, 1.2k updates | 0.0146 | 3 | 41 | 33 | 23 |
| + 30% rescue rows, lr 1e-4, 1.5k updates | 0.0095 | 0 | 39 | 33 | 27 |

A robustness probe (40 new episodes, 19 rescues) re-ran each rescue with extra
noise of sigma 0.1: only 35% of jittered re-runs still survive (median 2/8).
Rescues are mostly knife-edge open-loop sequences in a chaotic system, not a
consistent state-feedback correction, so regression on them averages to almost
nothing. Fit validation loss rose 0.0047 -> 0.0052 in the strong fit.

Conclusion: robustness must come from a consistent, state-dependent correction
law (how a noisy, drifting human stays upright: foot placement driven by the
extrapolated COM, and step timing that quickens or delays during recovery),
not from searched lucky sequences. Next: `scripts/balance_teacher_sweep.py`,
a capture-point foot-placement and step-timing layer on the resync teacher,
evaluated on training-source mirrors of the development disturbances.

## 7. A human balance law makes the teacher robust (10 November, CPU)

Human walkers, though noisy and drifting, stay upright mainly by placing the
next foot according to the extrapolated COM (Hof 2005). The resync teacher pins
its horizontal position to the reference and so never sees drift.
`scripts/balance_teacher_sweep.py` offsets that anchored position by
`k * (v_body - v_reference)` per horizontal axis (k in seconds), so a velocity
error appears as a position error the tracking teacher corrects by stepping.
Training-source mirrors of the development disturbances (sources 10-19, n=10
per cell; no development source used):

| k forward:lateral | calm | wind | lateral | back | mixed |
|---|---|---|---|---|---|
| 0 (plain resync) | – | 0 (5.5 s) | 4 | 2 | – |
| -0.15 / -0.30 | – | 0 | 0 | 0 | – |
| 0.15 | – | 2 (16.7 s) | 7 | 3 | – |
| 0.30 | 10 | 5 (24.3 s) | 8 | 6 | 0 |
| 0.45 | 10 | 9 | 6 | 4 | 0 |
| 0.60:0.30 | 10 | 10 | 7 | 2 | 0 |
| **0.60** | **10** | **10** | 6 | 5 | 0 |
| 0.90 | 8 | 3 | 3 | 1 | 0 |

The sign agrees with human mechanics (negative gains fail everything); wind
goes from 0/10 to 10/10 with calm intact. A crude step-timing variant (constant
phase lead of k_t x forward velocity error, clipped to 0.1 s) hurt every
condition; rhythm adaptation needs a gentler, rate-based form. Mixed (first
pulse a ~150 N arm jab) is unchanged. n=10: differences of 1-2 are noise.

Next: DAgger with the k=0.6 balance teacher as labeller on fly-graph student
states, with DART-style OU motor noise (sigma .05) on executed actions
(`scripts/dagger_collect.py --gains --noise`).

## 8. Fly-graph student learns the balance law (10 November, night GPU)

DAgger round 1 (`/home/mark/tmp/human-fly/claude/dagger/bal-r1`, 600 training-source
episodes, difficulty 1.0): the graph 28k student acts in 70% of episodes, the
k=0.6 balance teacher in 30%, both with OU motor noise sigma .05 per group; the
balance teacher labels every state (172,373 rows). Under that noise the student
fell in every episode, calm included (mean 4.7 s); the balance teacher walked the
full 15 s in 35/35 calm and 50/52 wind episodes.

Fine-tune (`artifacts/claude/bc/graph-bal1`): init graph 28k, 50% DAgger rows,
batch 4096, lr 5e-5 cosine to 1e-5, 4,000 updates on the RTX 5080 (user granted
GPU until 08:00). Original-split validation loss 0.0047 -> 0.0097 (the original
labels come from the teacher without the balance law).

Development cases, paired on the same 20 cases per condition (unassisted native
physics, zero teacher calls; `artifacts/claude/eval/graph-bal1-n20`):

| Condition | graph 28k | graph + balance DAgger r1 |
|---|---|---|
| calm | 16/20 (27.0 s) | **20/20** (30.0 s) |
| wind | 0/20 (9.0 s) | **4/20** (16.6 s) |
| lateral | 2/20 (11.1 s) | **13/20** (21.0 s) |
| back | 0/20 (3.9 s) | **6/20** (12.0 s) |
| mixed | 0/20 (3.8 s) | 0/20 (3.9 s) |

Every muscle command still passes through the FlyWire graph.

DAgger iterations (same 20 development cases per condition; survivors/20, mean s):

| Student | calm | wind | lateral | back | mixed |
|---|---|---|---|---|---|
| graph 28k | 16 | 0 (9.0) | 2 | 0 | 0 |
| r1, 50% DAgger rows (`graph-bal1`) | 20 | 4 (16.6) | 13 | 6 | 0 |
| r1, 80% rows, 8k updates (`graph-bal1x`) | 20 | 9 (22.6) | 12 | 6 | 0 |
| r2, r1+r2 data, 50% (`graph-bal2`) | 20 | 12 (25.9) | 14 | 9 (15.8) | 0 |

Round-2 collection with `graph-bal1` acting under sigma .05 motor noise: calm
90/90 episodes completed (round 1: 0/89), wind 109/127 (0/116), jab 16/102,
shove 0/109; the balance teacher itself completes 0/49 difficulty-1.0 shoves, so
it cannot yet label strong shoves. Mixed first pulses change lateral velocity by
up to ~1 m/s in 0.5 s (vs ~0.2 m/s for the lateral condition) and defeat the
teacher too; they need multi-step/crossover recovery.

Round 3 (`graph-bal3x`, r1-r3 data, 80%): calm 20, wind 15 (28.5 s), lateral 13,
back 7 — a plateau against r2-80% (`graph-bal2x`: calm 20, wind 15 (26.5 s),
lateral 14, back 10). The student is now at roughly its labeller's level, so
further rounds with the same teacher add little.

Teacher sweep 3 (training mirrors, n=10, wind/lateral/back survivors):
0.6:0.6 → 10/6/5; 0.45:0.3 → 10/7/4; 0.6:0.45 → 9/7/5. Gentle rhythm adaptation
(leaky phase lead, rate k): +0.2 → 0/4/2, +0.5 → 0/0/0, −0.2 → 8/5/5. Steering
this teacher's reference phase, even smoothly, hurts: a phase-shifted reference
appears to it as a large tracking error. Rhythm still varies naturally because
the hard phase estimator follows the body each tick, but rhythm as an active
recovery strategy must come from training, not from this teacher's inputs.

Teacher ceiling check on the same 100 development cases (`teacher:balance`, gains
0.6:0.6 fixed from training-source sweeps; `artifacts/claude/eval/teacher-balance-n20`):
balance teacher calm 20, wind 14, lateral 15, back 7, mixed 0, against the
fly-graph `graph-bal2x` student calm 20, wind 15, lateral 14, back 10, mixed 0.
The unprivileged fly-graph student now equals the privileged balance teacher.

## 9. Full development matrix, held-out headline (10 November)

`graph-bal2x` (DAgger r1+r2 data, 80% rows, from `graph-bal1x`) on all 500
development cases (`artifacts/claude/eval/graph-bal2x-full/report.json`): calm
100/100 (30.0 s), wind 69/100 (26.1 s), lateral 61/100 (19.8 s), back 42/100
(15.0 s), mixed 0/100 (4.2 s).

The n20 subset (pair % 10 < 2) was used to choose between variants, so the clean
figure is the 400 cases with pair % 10 >= 2, paired case by case against graph
28k (`scripts/paired_heldout.py`):

| Condition (n=80) | graph 28k | graph-bal2x | gained | lost |
|---|---|---|---|---|
| calm | 70 (28.3 s) | **80** (30.0 s) | 10 | 0 |
| wind | 0 (9.6 s) | **54** (26.0 s) | 54 | 0 |
| lateral | 23 (12.7 s) | **47** (19.2 s) | 25 | 1 |
| back | 1 (4.0 s) | **32** (14.5 s) | 31 | 0 |
| mixed | 0 (4.0 s) | 0 (4.4 s) | 0 | 0 |

Motor-noise robustness (training sources, sigma .05 OU noise, 15 s): the 28k
student completed 0/89 calm and 0/116 wind episodes; by DAgger round 3 the
student acting completed 84/84 calm and 108/120 wind. Only motor noise was
tested, not sensor noise.

Recovery-search probe repeated on `graph-bal2x` (40 episodes): 9/28 falls
rescued, including 2 whole shove episodes (fragile 28k student: 0/9), but
rescues still survive only 28% of small jitters, so muscle-space search still
finds luck rather than a rule. A search in the balance teacher's low-dimensional
offset space is the next candidate for exceeding the teacher on shoves.

## 10. Rescue search in the balance teacher's offset space (10 November, CPU)

`scripts/offset_search.py`: when the `graph-bal2x` student is about to fall, the
k=0.6 balance teacher takes over for 1 s from the student's own state with an
extra time-varying foot-placement offset (forward, lateral; 5 knots, 10 numbers),
searched by a small cross-entropy method starting from plain takeover; the
student must then carry on past the nominal fall. Labels are the teacher's
coordinated actions in the takeover window. Training sources, difficulty 0.8.

Pilot (40 episodes, jitter probe sigma 0.05 m on the knots): jab 5/5 falls
rescued, shove 11/26; rescues survive jitter 50% (jab) and 55% (shove), against
21-28% for muscle-space rescues on the same student. Plain takeover without a
searched offset rescues only 1/16. Collection r1 (300 episodes): jab 26/42 and
shove 46/163 falls rescued; with rescues 62/73 jab and 19/86 shove episodes reach
15 s; 3,600 label rows (`/home/mark/tmp/human-fly/claude/offset/r1`).
Fine-tunes on CPU from `graph-bal2x` (1,500 updates, batch 1024, lr 3e-5 to 1e-5,
DAgger r3+r4 at 60% of each batch) with and without the rescue rows at 10%.
Deterministic replay of the 300 collection episodes (falls):

| Student | jab /73 | shove /86 | wind /82 | calm /59 |
|---|---|---|---|---|
| graph-bal2x (unchanged) | 32 | 82 | 0 | 0 |
| control, DAgger only (`graph-off1-ctrl`) | 32 | 78 | 0 | 0 |
| + offset rescue rows (`graph-off1`) | 31 | 79 | 2 | 0 |

Negative: the rescue rows add nothing over the control. A searched offset
programme is timed from the takeover start, which the student cannot observe, so
it is not a function of the student's state even when it is robust to jitter.
Implication: improve the labeller as a consistent state-feedback law (a few
parameters optimised over many training episodes, like the gain sweeps), rather
than searching per-episode programmes.

Teacher sweep 4 (training mirrors, n=10, wind/lateral/back survivors; low-pass
filter time constant tau on the velocity error): 0.6 raw → 10/6/5 (21);
0.6 tau .1 → 9/8/3 (20); 0.6 tau .25 → 7/6/6 (19); 0.9 tau .1 → 10/7/4 (21);
0.9 tau .25 → 8/6/5 (19); 1.2 tau .25 → 9/5/6 (20). All within noise of the
current setting: smoothing the pelvis velocity error does not raise the
teacher's ceiling. The simple foot-placement rule is saturated at roughly
wind 10/10, lateral 6-8/10, back 5-6/10, mixed 0; stronger shoves need a
different mechanism (extra/crossover steps, trunk and arm momentum), not
retuning this rule.

## 11. Head motion (10 November, CPU)

Prompted by the user: in humans the head leads intentional movement and lags
unwanted movement (head-in-space stabilisation by inertia and neck reflexes),
except when the head itself is hit.

**Measured (k=0.6 balance-teacher rollouts on training mirrors, 42 push
onsets; kinematics recomputed from saved qpos).** Correction: the
`head_neck` marker used by `scripts/head_lag.py` is the body origin, i.e. the
neck joint on top of thoracic1; the head's centre of mass is 17.5 cm above it.
With the head centre of mass and segment angular velocities: velocity change
along the push at 40 / 100 ms is pelvis 0.01 / 0.09 m/s, neck base 0.14 / 0.22,
head centre of mass 0.20 / 0.26. The change in pitch/roll angular velocity is
head 1.26 / 1.72 rad/s against thorax 0.78 / 0.83: the head rotates more than
the pushed trunk (whiplash), where a human head rotates less. In calm walking
head pitch/roll rate is 1.13 rad/s RMS against thorax 0.66 and head
centre-of-mass horizontal acceleration 6.1 m/s^2 RMS. Nothing in the teacher or
student stabilises the head. (Pelvis is body 1, so the sweep-5 'com' source is
the whole-body centre of mass; the PPO head cost and the sweep-5 'head' source
use `mjOBJ_BODY`, the head centre of mass.)

**Teacher sweep 5: which motion drives the foot-placement offset** (training
mirrors, n=10, wind/lateral/back survivors; pelvis 0.6 reference 10/6/5 = 21):
centre of mass 0.6 → 10/7/5 (22), 0.9 → 8/5/6 (19); head 0.6 → 3/4/3 (10),
0.9 → 0/0/0; centre of mass + 0.5 (head − pelvis) 0.6 → 6/7/5 (18), 0.9 →
2/6/2 (10). Centre of mass equals pelvis (within noise). Stepping on head
velocity is strongly destabilising: in this body the head's motion is mostly
trunk wobble, not whole-body momentum. This matches the human picture: the head
is a reference to be kept still, not the signal to step on.

**Consequence:** head stabilisation becomes an objective, not an input. PPO
gains an optional head cost (`--head-weight`; horizontal head acceleration
scaled by 4 m/s^2 plus pitch/roll rate scaled by 2 rad/s, squared, clipped at
10; yaw free). Smoke test from `graph-bal2x` (4 workers, lr 2e-6): KL
0.06 → 0.009, head acceleration ~6 m/s^2 RMS, pitch/roll rate ~1.1 rad/s under
mild disturbances. Two 6-hour CPU runs started from `graph-bal2x` with the same
seed: head weight 0.05 and a control without it
(`/home/mark/tmp/human-fly/claude/ppo-bal2x-{head,ctrl}`). Head leading
intentional movement needs episodes with changing speed or heading commands;
deferred to the goal-pursuit work.

**PPO result (6 h each, 4.4M steps, CPU, 6 workers; negative for robustness).**
Training fall rates did not move in either run (late iterations: shove 455/455
falls, jab ~82%, wind ~5%, calm 0): at difficulty 1.0 the shoves are
unrecoverable and calm/wind almost never fall, so survival gives little
gradient. n20 selection cases, paired against `graph-bal2x`
(calm/wind/lateral/back/mixed survivors 20/15/14/10/0):
head-cost run 20/12/18/8/0 (gained 7, lost 8); control 20/15/14/9/0 (gained 4,
lost 5). Both within noise. The head cost calmed the whole upper body, not the
head relative to the trunk (pre-disturbance windows of the n20 rollouts):
head centre-of-mass acceleration 5.89 → 5.55 m/s^2 RMS (control 5.82), head
pitch/roll rate 1.11 → 1.02 rad/s, thorax 0.69 → 0.63; head/thorax ratio 1.6 in
all three. After pushes the head still rotates about 1.5x the thorax, so no
neck stabilisation reflex emerged. Next: an adaptive per-kind curriculum that keeps each disturbance
kind near 50% survival, so the reward actually discriminates.
The neck is actuated: 54 of the 700 muscles span the three `T1_head_neck`
joints (sternocleidomastoid, scalenes, longus colli, splenius, trapezius ...;
passive joint stiffness 10, damping 5), so head-in-space stabilisation is
physically available to the controller; it has simply not been learned.

## 12. Can the walking teacher follow dance/fight/footwork clips? (10 November, CPU)

User suggestion: learn mocap dance/fight moves to broaden recovery motions.
`scripts/clip_teacher_probe.py` appends a retargeted clip
(`artifacts/mocap/oriented-curriculum-20261104/<id>/reference.npz`) to the
privileged teacher's trajectory bank, starts the body in the clip's first frame
and lets the clock teacher track it. Control through the identical splice: the
teacher's own walking cycle runs 3.0 s without falling. Every clip fails within
about 1.5 s: walk (ACCAD) 1.00 s, side_left 1.34, side_right 1.54,
quick_side 1.00, stance 0.86, basketball 0.86, dance_steps 0.74, jab_left 1.46,
jab_right 0.94, tai_chi 0.74; pelvis-relative marker RMS 28-41 cm until the
fall. The teacher was trained on a single 1.17 s walking cycle at 1.04 m/s; the
retargeted ACCAD walk moves at 1.53 m/s with a different root orientation, and
the side-steps barely progress forward. The teacher is a single-gait
specialist, so splicing clips into it cannot supply new recovery moves. (The
4 November audit reported ~250-550 N of missing root force for the pilot
retargets. **Correction, 12 November:** its samples had no foot contacts, so
that force is mostly body weight held off the floor, not evidence of dynamic
inconsistency; see §14.)

Using the clips therefore means learning a general muscle-driven motion
tracker (MuscleMimic/KINESIS style: ~1e8 samples) on physics-consistent
references. Native CPU runs ~400 decisions/s; the MuJoCo Warp backend measured
~2,000-9,000 decisions/s at 64-1,024 worlds (random-stub, 8 November) but is not
qualified for sustained runs (telemetry hangs, float32 drift vs native).

## 13. PPO with an adaptive per-kind curriculum (10-11 November, CPU, 6 h; negative)

`ppo_finetune --adaptive .5`: each disturbance kind's difficulty is moved after
every iteration towards 50% falls; lr 5e-6, head weight 0.05, from `graph-bal2x`,
3,263 iterations / 5.0M steps. The curriculum held each kind near 50% falls
throughout (jab 0.63-0.80, shove 0.29-0.35, wind 1.9-2.6) but difficulty never
trended upward, i.e. no measurable robustness gain during training; calm 0
falls in ~1,200 episodes; head acceleration 6.30 → 5.75 m/s^2, anchor drift
0.0006 → 0.008. n20 selection, paired against `graph-bal2x`: calm 20 → 20,
wind 15 → 8 (gained 2, lost 9), lateral 14 → 16 (2, 0), back 10 → 6 (0, 4),
mixed 0 → 0. Net worse. Both runs with the head cost show the same pattern
(lateral up, wind and back down); the control without it was neutral. A likely
reason is that penalising fore-aft head acceleration suppresses the sagittal
corrective motion that wind and back pushes need; untested.

Conclusion for PPO on native CPU physics at ~250 steps/s: three 6-hour runs
(13.8M steps in total) gave no robust gain over the DAgger-trained student.

## 14. Motion tracker (T1) on the GPU (12 November, night; negative)

**Setup:**
- PPO on the fly-graph student with a zero-initialised reference-motion input
  (DeepMimic imitation reward). It trained on the training clip bank with 512
  MuJoCo Warp worlds.
- The run lasted about 5.5 h, 18.7M decisions at about 1,200/s, using 3.75 GB
  of VRAM.
- Gates passed:
  - Gate A: 1,099 decisions/s at 512 worlds.
  - Gate B: the Warp simulator agreed with the native one to within ±2
    survivors per condition.

**Results** (CPU-simulator evaluation; the zero baseline is the unchanged
student with the reference input switched off):

| | Train completed | Train mean fraction | Train marker error (m) | Dev completed | Dev mean fraction | Dev marker error (m) | Teacher walk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero baseline | 4/25 | 0.585 | 0.221 | 2/13 | 0.554 | 0.200 | 100 % |
| best save at lr 1e-6 (00088) | 2/25 | 0.577 | 0.223 | 3/13 | 0.596 | 0.207 | 100 % |
| saves at lr 3e-6, reference ×100 | 2–4/25 | 0.58–0.61 | 0.224–0.227 | 1–3/13 | 0.57–0.61 | 0.204–0.212 | lost |

- At lr 1e-6, the policy hardly used the reference: reference-layer mean |w|
  reached 1.2e-3 by the end.
- At 3e-6 with the reference layer at ×100, the student lost the teacher
  walk.
- No save is adopted, and the retained controller is unchanged. Details are
  in `docs/gpu-night-plan-20261112.md`, under "Night results".

**Diagnosis, 12 November afternoon (CPU).** Are the clips trackable at all?
`scripts/probe_reference_contact.py` measures how each training-bank
reference frame meets the floor (`artifacts/claude/eval/reference-contact/`):

| Clip | Frames floating > 5 mm | Median float | Deepest penetration | Zero-tracker native mean fraction |
| --- | --- | --- | --- | --- |
| jab_left / jab_right | 0 % | — | 1–2 mm | 0.51 / 0.70 |
| stance | 3 % | 9 mm | 2 mm | 0.64 |
| walk / side_left / side_right | 42–53 % | 10–17 mm | 1–7 mm | 0.43 / 0.81 / 0.62 |
| basketball | 47 % | 18 mm | 18 mm | 0.53 |
| dance_steps | 66 % | 33 mm (max 70) | 88 mm | 0.45 |
| teacher_walk (control) | 0 % | — | 25 mm | 1.00 |

- **Floating does not predict tracking loss.** The perfectly grounded jabs
  lose tracking about as often as clips that float 1–2 cm, and the 0.4 m
  limit is a pelvis-relative limb error that a centimetre of float cannot
  produce. The failure is that the policy does not make the limb movements:
  a learning problem, not one of infeasible references.
- **Exception:** dance_steps is inconsistent (up to 7 cm float and 9 cm
  penetration) and should be fixed or dropped.
- **Root help is not a usable test.**
  `scripts/probe_reference_feasibility.py` tracks each clip under full-state
  PD help, using the effective inertia `((M^-1)_ss)^-1` of the assisted
  degrees of freedom for stability.
  - Full help tracks every clip to 1–3 cm.
  - Without root help, ideal joint torques have no balance feedback and lose
    even the teacher walk.
  - The root help measured under full help (~400–580 N) is a stiffness-sharing
    artefact. The stiff root spring carries the weight whatever the clip, so
    it does not separate feasible clips from infeasible ones.

## 15. Why the tracker's reference layer breaks the walk (13 November, power-cut night + CPU)

Details are in `docs/gpu-night-plan-20261113.md`, under "Night results".

- **The run.** At base lr 1e-6 with only the reference layer at ×300, the
  training teacher walk collapsed within 15 minutes:
  - lost episodes rose from 3 % to 82 % between iterations 590 and 620;
  - the power cut ended the run at 01:43.
- **Save 598.** On the training bank it completed 4/25 against the seed's
  2/25. Development is within noise (0.586 against 0.561, excluding the
  teacher walk). Teacher-walk marker error tripled (0.040 → 0.130 m).
- **Direction, not size.** Only the reference layer was swapped:
  - Random weights at two to four times the learned mean |w| leave the
    20 s native walk intact (0.039–0.046 m).
  - The learned update degrades it (0.130 m), and its reverse makes the
    tracker lose the walk.
  - The update is low-rank: five singular values carry 90 %.
  - The updates of two runs from the same start are nearly orthogonal
    (cosine 0.035; column-shuffled null below 0.005).
  - Reading: each run drifts in its own direction. Because the reference
    input is absolute (never zero), that drift changes behaviour on every
    clip, the teacher walk included.
- **Input normalisation bug.** The heading inputs (cos, sin of the heading
  difference) were z-scored against a bank with no heading spread. The
  1e-2 clamp therefore amplified any heading error 100× (clamped at ±10).
- **Next.** The 14 November night tests a tracking-error input: reference
  minus the current pose, scaled by the errors' own spread measured in the
  first rollout. It also adds a training tripwire with rollback to the
  latest healthy save. See `docs/gpu-night-plan-20261114.md`.

## 16. Tracking-error reference input (14 November, night; negative)

Details are in `docs/gpu-night-plan-20261114.md`, under "Night results".

- **The run.** The reference input became the tracking error (reference
  minus the current pose), with the heading as (cos d − 1, sin d).
  - It trained from graph-bal2x with a zero reference layer, at base lr
    1e-6 and reference layer ×300, then ×100 and ×30.
  - Two training runs used about 2 h 50 min of GPU time. A tripwire flaw
    (start-up bias right after resumes) left the GPU idle from 01:24 to
    05:03.
- **Stability: fixed.** All seven natively evaluated saves kept the 10 s
  teacher walk at 0.037–0.040 m. The absolute input's save 598 reached
  0.130 m.
- **Tracking: no gain.**
  - Development mean fraction (teacher walk excluded): 0.552 at save 8,
    then 0.592–0.596 from save 44 to save 199 and 0.567 at save 325 (a
    tai_chi start dropped from 0.98 to 0.59). Zero tracker: 0.554; best
    absolute-input save: 0.596.
  - Completions: 2–3/13. Marker error: 0.200–0.206 m.
  - No save meets the bar (0.62 or 4/13, marker error ≤ 0.20 m); none is
    adopted.
- **Why nothing was learned (review, same day; plan doc "Reading").**
  - The dev "gain" is one start (tai_chi@0.67). The other 11 non-walk
    starts are within ±3 ticks of the zero tracker.
  - The training clip lost-or-fell rate stayed at 0.68–0.71 throughout.
  - The KL early stop allowed only 2–3.5 actor steps per iteration. The
    logged 3.5e-4 is diluted by a divisor that counts the critic's
    minibatches; undiluted it is 0.04. The steps were noise-dominated.
  - Off the walk, graph-bal2x latches into a saturated co-contraction
    pattern (about 6 % of groups live), and "lost" episodes are falls in
    progress. An additive pre-tanh reference input and pre-tanh noise
    therefore have little authority.
- **Tripwire.**
  - The training teacher walk's loss rate in error mode is 7–9 %, so a
    15 % threshold over about 100 episodes is only about 2.5σ above it.
  - Two trips, probably noise, cost about 40 minutes.
  - Fixed during the night: the trainer ignores the first 50 iterations
    after each start (`--guard-warmup`).

## 17. Exploration noise, not the optimiser, limited the tracker (16 November, night)

Details are in `docs/gpu-night-plan-20261116.md`, under "Night results".

- **The ±3 input clamp fails the disturbance gate.** Clamping the retained
  controller's normalised inputs at ±3 (±5) cut survivors under pushes from
  behind from 10 to 4 (7) of 20; calm unchanged, lateral and wind slightly
  better. Rejected for now (`--obs-clamp`, default 10, stays in the code).
- **Updates.** A full-rollout actor update with an adaptive KL region
  (`--full-batch-update`), the teacher walk at about 20 % of ticks, and a
  300-episode tripwire window gave no trips in 478 iterations.
- **σ = 0.05 (arm A, 148 iterations): nothing learned.**
  - Lost-or-fell per clip 0.684 → 0.679; reward unchanged; 36 steps undone
    for exceeding the KL region.
  - A KL of 0.02 across 138 groups at σ 0.05 lets the mean output move only
    about 0.001 per update.
- **σ = 0.135 (arm B, 193 iterations): slow, steady progress.**
  - Every actor step accepted; reference weights grew 3× faster than at
    σ 0.05; loss 0.677 → 0.663; reward 0.592 → 0.605.
  - Native: B 193 dev mean fraction 0.614 (zero tracker 0.554; bar 0.62),
    3/13 completions (bar 4/13), error 0.1985 m, teacher walk 0.039 m.
    Four starts improved, none got worse by more than 0.02. One of the
    gains is the bistable tai_chi@0.67 start (+0.43 of the +0.72 summed).
  - **Not adopted** (misses the bar by 0.006 and one completion), but it is
    the first run whose development score rose steadily with training.
- **Easy clips only (arm C, 137 iterations, σ 0.135):** smaller
  development gain (0.567); not better than training on all clips.
- **Next:** continue B for a whole window; try a larger σ; evaluate every
  arm's last save; a denser development start grid.

## 18. A wide exploration noise lets the tracker keep improving (20 November, night)

Three arms seeded from the 16 November B save (iteration 193) at σ 0.135, 0.25 and 0.35; details in
`docs/gpu-night-plan-20261120.md`. The night started late (01:30): a disk cleanup had deleted the CUDA
environment, which was rebuilt (`ops/keep-list.md`).

- **σ 0.35 kept improving:** dense development mean fraction 0.679 → 0.723 over 300 iterations (zero tracker
  0.633, seed 0.683). Old 13-start grid at the last save: 0.708, 6/13 completions, error 0.186 m, teacher walk
  0.035 m, so it clears the success bar. σ 0.25 stayed flat (0.68–0.70). σ 0.135 ran at half the learning rate
  after a restart and drifted back to 0.668.
- Two tripwire trips at σ 0.35 (guard rate 0.160 against 0.15) were handled by the rollback; no more after 291.
- Training was healthy in all arms: no rejected actor steps, std fixed, teacher walk 0.033–0.039 m on every save.
- **Not adopted yet:** the calm/wind/lateral/back matrix against graph-bal2x has not been run for the tracker
  (needs a reference-feeding adapter in `eval_student`).

## 19. The tracker kept improving for another 510 iterations at sigma 0.35 (21 November, night)

Arm G continued F 527 (σ 0.35, walk share 0.035) for iterations 528–1037; details in
`docs/gpu-night-plan-20261121.md`.

- Dense development mean fraction 0.723 → **0.798** (zero tracker 0.633), steadily, no plateau. Old 13-start grid
  at the last save: 0.772, 7/13 completions, error 0.175 m, teacher walk 0.041 m: the success bar is cleared well.
- Training was clean: no rejected actor steps, no tripwire trips (peak guard rate 0.10 of 0.15).
- Arm H (walk share 0.07) was cut short at iteration ~684 when systemd killed the unit at 05:47 (an operator error
  in `RuntimeMaxSec`); through iteration 609 it matches G.
- H at iteration 681 equals G at 683 (dense 0.744 / 0.743): walk share 0.07 had no effect.
- **Not adopted:** the push-from-behind survivors fall with training: graph-bal2x 8/20, B 193 8/20, F 527 1/20,
  G 1037 0/20 (lateral improves, 12 → 14; calm 20/20). The tracker gains on motion clips are paid for in recovery.
  Next: train with force pulses (the review matrix's back and lateral pushes) in the tracker's episodes.

## 20. Training with review-strength back pushes (22 November, night)

Arms I and J continued G 1037 (σ 0.35) with 25% and 50% of episodes replaced by one back push at the review matrix's
strength (30–90 N, 30–60 ticks); `docs/gpu-night-plan-20261122.md`. (Correction to §19: the tracker's episodes did
contain pushes, but only 9–42 N from random directions.)

- Clean training in both (no rejected steps, no rollbacks; guard rate peak 0.21 and 0.35 of the loosened 0.35).
- Motion score kept or improved: dense dev I 1233 0.807, J 1140 0.817 (G 1037 0.798); old grid 0.780 / 0.781;
  teacher walk 0.036 / 0.042 m.
- Back-push survivors of 20: graph-bal2x 8, G 1037 0, **I 1233 3, J 1232 0** (mean fraction 0.495 / 0.381; G 0.375).
  J 1232 dense dev 0.796, old grid 0.766 (7/13, 0.163 m, teacher walk 0.043 m). More push exposure (50% against 25%)
  did not help, so the back-push hypothesis is not supported by this night; both arms fail the gate.
- No controller fell in any back-push run; "lost" means marker error above 0.4 m against the clip. The proxy measures
  loss of reference, not balance. Next step: re-run the back condition without stopping at reference loss, and record
  falls and upright recovery at the end of the walk, before spending another night.

## 21. The back-push gate re-checked without stopping at reference loss (24 November)

`eval_tracker --keep-going` runs each disturbance case to the walk's end (11 s) or a physical fall, instead of stopping at
the first marker error above 0.4 m. Same cases as §18–§20 (teacher walk from clip frame 0, the review matrix's pulses,
20 cases per condition). Results in `~/tmp/human-fly/claude/night-20261124/analysis/keep-*` (report.json per controller).

**Correction to §18–§20: the tracker does fall.** Those runs stopped at the first reference loss, a few ticks into the
push, before any fall could register, so "no physical falls" was an artefact. Run to the end, every lost case is a
physical fall (fell = lost in every row), so the 0.4 m proxy was a fall detector all along and the gate stands.

| Controller | back: fell / 20 | back: no fall | lateral: fell / 20 |
|---|---|---|---|
| graph-bal2x (zero tracker) | 12 | 8 | 8 |
| G 1037 | 20 | 0 | 6 |
| I 1233 (25% back pushes) | 17 | 3 | 7 |
| J 1232 (50% back pushes) | 20 | 0 | 6 |

- Back push: the tracker falls where graph-bal2x stays up. Falls come roughly 55–190 ticks after the push starts, at the
  same tick as graph-bal2x's or up to about 50 ticks earlier on the cases both lose. I's three survivors are three of the
  five weakest pushes (impulse 1700–1900 N·ticks); graph-bal2x also survives some strong ones (case 011, 3383 N·ticks), the
  tracker none. So the tracker's push tolerance is lower, not merely noisier.
- Lateral: the trackers fall slightly *less* than graph-bal2x (6–7 against 8).
- Mixed: every controller falls in all 20 cases (graph-bal2x included), so mixed does not discriminate.
- Reading: back-push training at these shares and lengths (§20) does not repair it; more exposure (J) was no better than
  less (I). Candidate cause under test: the reference-error input leaves its training range in a push and drives the
  legs (diagnostic runs of G 1037 with the reference features scaled or clamped, `hf-ref-*`).

### Which part of the tracker causes the back-push falls (G 1037, back condition, 20 cases, falls out of 20)

Evaluation-only knobs on the reference input (`eval_tracker --ref-gain / --ref-clamp / --ref-zero`), no retraining:

| Variant | Falls |
|---|---|
| graph-bal2x (zero tracker) | 12 |
| G 1037, reference ignored (gain 0) | **12** |
| gain 0.5 | 18 |
| reference clamped to ±1 (normalised) | 18 |
| clamped to ±3 | 20 |
| full reference (as trained) | 20 |
| zero one feature group only: markers / velocity / height / heading / joints | 17 / 19 / 20 / 20 / 18 |

- With the reference ignored G 1037 falls exactly as often as graph-bal2x (12), so the back-push weakness comes entirely
  from the reference input; the base network kept its push response through 1037 iterations.
- The harm grows with the reference's weight (12 → 18 → 20) and no single feature group carries it (every group zeroed
  alone leaves 17–20 falls), so it is the whole reference pull toward the clip after the pose is displaced, not for example
  the velocity error alone. My guess that velocity-error braking was the cause is rejected.
- Training with back pushes (§20) could not fix this at 195 iterations; the reference layer is trained at lr ×100 on
  episodes that mostly never see a push.

### An inference-time gate on the reference (G 1037; no retraining)

Per-tick trace (`--trace`): after a back push the reference-error **velocity** norm climbs from about 0.15 to above 0.8
within ~25 ticks, while the mean marker error is still 0.06–0.10 (it reaches 0.4 only ~10–20 ticks before the fall); in
calm walking the velocity norm never exceeds 0.38. So the gate has to act on velocity error and hold, not on marker error.
`eval_tracker --gate-on vel --gate-lo L --gate-hi H --gate-hold N` multiplies the normalised reference by
clip((H − v)/(H − L), 0, 1), kept at its lowest value of the last N ticks.

Back condition, first 20 cases (falls; graph-bal2x 12, ungated 20) and the dense development grid (ungated 0.798):

| Gate | back falls | dense dev | old grid | teacher walk |
|---|---|---|---|---|
| marker error 0.15–0.25 / 0.2–0.3 / 0.25–0.35 | 20 / 20 / 20 | 0.798 | 0.773–0.775 | 0.041 |
| velocity 0.5–0.9, no latch | 19 | 0.783 | 0.766 | 0.041 |
| velocity 0.6–1.2, no latch | 19 | 0.793 | 0.777 | 0.041 |
| joint error 0.8–1.2, no latch | 14 | 0.686 | 0.659 | 0.041 |
| velocity 0.4–0.6, latch 100 | 14 | 0.691 | 0.655 | 0.038 |
| velocity 0.3–0.5, latch 50 | 12 | 0.694 | 0.657 | 0.039 |
| **velocity 0.5–0.9, latch 100 (A)** | **12** | 0.748 | 0.727 (7/13, 0.179 m) | 0.041 |
| velocity 0.6–1.0, latch 100 (B) | – | **0.785** | **0.774 (8/13, 0.175 m)** | 0.041 |

Held-out back cases 20–59 (40 cases; the thresholds were chosen on cases 0–19): graph-bal2x falls 27, ungated G 1037 **36**,
gate A **24**, gate B **25**, gate A with latch 150 **24**. Gate A on the first 20 calm / lateral / mixed cases: 0 / 7 / 20
falls (graph-bal2x 0 / 8 / 20 on the same cases; ungated G 6 on lateral). So a gated G 1037 is at the graph-bal2x level on back
pushes (slightly better on the held-out set) while keeping most of the motion score (B: dense 0.785 against 0.798).

**Paired matrix, G 1037 with gate B against graph-bal2x** (identical pulses, 11 s walk, run to the end, falls out of n;
`night-20261124/analysis/m-*`):

| Condition | n | graph-bal2x falls | G 1037 + gate B falls | B-only / zero-only falls |
|---|---|---|---|---|
| calm | 40 | 0 | 0 | 0 / 0 |
| wind | 40 | 5 | 4 | 1 / 2 |
| lateral | 100 | 44 | **38** | 7 / 13 |
| back | 100 | 62 | 64 | 10 / 8 |

Back survivors 36 against 38 (the gate's allowance is 2 cases per 20, i.e. 10 per 100): **the gated tracker passes the
back-push gate and is level or better elsewhere** (mixed: all controllers fall 20/20, no information). With the old-grid
bar (dense 0.785, old 0.774, 8/13, 0.175 m, teacher walk 0.041 m) G 1037 + gate B meets every adoption criterion on this
proxy. Remaining before adoption: the gate has to be part of the policy (it is an `eval_tracker` flag), a check on the
original 500-case review matrix's own source states (the proxy starts from clip frame 0), and the final save of tonight's
arm K gated the same way.

## 22. Night 25 Nov: continuing G 1037 (arm K) with the velocity gate

Arm K continued G 1037 (σ 0.35, no back pushes) for 544 iterations (`docs/gpu-night-plan-20261125.md`): clean, no
rollbacks. Dense development score 0.798 → 0.856 at iteration 1485 (last save 1581: 0.842), then flat. Old grid 0.801–0.820,
teacher walk 0.038 m. Gated like G 1037 in §21 (velocity 0.6–1.0, latch 100), K 1581: dense 0.814, old 0.819 (8/13),
back falls 11/20 first cases and 24/40 held-out against graph-bal2x 12/20 and 27/40. Ungated K 1581 falls in 16/20 back cases.
Against B 193 (0.683) the best save gains 0.17 and the last 0.16; against the zero tracker (0.633), 0.22 and 0.21.

Paired matrix, K 1581 + gate B against graph-bal2x (same pulses as §21; falls out of n; `night-20261125/analysis/m-K-*`):

| Condition | n | graph-bal2x | K 1581 + gate | gate-only / zero-only falls |
|---|---|---|---|---|
| calm | 40 | 0 | 0 | 0 / 0 |
| wind | 40 | 5 | 6 | 3 / 2 |
| lateral | 100 | 44 | **27** | 0 / 17 |
| back | 100 | 62 | **59** | 9 / 12 |

K 1581 with the gate is level with graph-bal2x on back pushes (59 against 62 falls), clearly better on lateral pushes
(27 against 44, no case lost that graph-bal2x kept), level on wind and calm: it meets every criterion of the walk proxy,
with a better motion score than G 1037 (dense 0.814 gated, 0.842 ungated; old grid 0.819, 8/13, 0.158 m).


## 23. Night 26 Nov: training with the gate in the loop (arms L and M)

Both arms start from K 1581 with `--vel-gate 0.6,1.0,100` (the gate is stored in each tracker save and applied by
`eval_tracker` by default). L: gate only, 193 iterations to 1774. M: gate plus 25% review-strength back pushes, 178
iterations to 1759. No rollbacks, rejected steps or restarts; guard rate peaks 0.07 (L) and 0.18 (M).

| Save | Dense dev | Old grid | Completions /13 | Error | Teacher walk |
|---|---|---|---|---|---|
| K 1581 gated (seed) | 0.814 | 0.819 | 8 | 0.158 | 0.038 |
| L 1774 | 0.822 | 0.792 | 6 | 0.166 | 0.035 |
| M 1759 | 0.799 | 0.808 | 6 | 0.165 | 0.036 |
| (best M, 1635) | 0.835 | 0.822 | 9 | 0.159 | 0.038 |

Paired matrix, physical falls against graph-bal2x (same pulses): calm 0/0/0 (graph-bal2x, L, M), wind 5/5/7 of 40, lateral
44/27/28 of 100, back 62/62/57 of 100; back first 20 12/14/11, held-out 40 27/25/25. K 1581 gated: 0/6/27/59.

Findings. (1) Training under the gate did not recover the 0.03 the gate costs: the gated dense score is flat at about 0.80–0.82
(the ungated K plateau was 0.84). (2) Back pushes in the episodes did not measurably change the back-push level (57 against
59–62 falls, binomial noise about ±5): the gate, not training, holds the back condition. (3) Every candidate (K 1581 + gate,
L 1774, M 1759) is level with graph-bal2x on calm, wind and back, and far better on lateral (27–28 against 44). (4) M's dense dev
is noisy between saves (0.791–0.835), so a last-save choice carries about ±0.02.

Adoption criteria on the walk proxy are met by all three: old-grid bar (dev ≥ 0.62 or ≥ 4/13, error ≤ 0.20 m, teacher walk ≤ 0.06 m),
back falls within the allowance, calm and lateral level or better. Not yet done: the 500-case review matrix's own source states
(not aligned with the clips, so the proxy stays a proxy), and the gate in whatever code deploys a tracker other than
`eval_tracker`/`gpu_tracker`. Raw results: `night-20261126/analysis/{backgate,heldgate}-L1774`, `m-L-*`, `m-M-*`.

## 24. Night 27 Nov: lower exploration noise from L 1774, and the review matrix with real source states

**Question.** From L 1774 (σ 0.35, gated, dense dev 0.822), does a lower training σ (arm P 0.25, 212 iterations; arm Q 0.15,
226 iterations; `--resume-log-std`) raise the gated dense dev score?

**Result: no.** Dense dev stays in L's band (P 0.797–0.819, last 0.803; Q 0.797–0.820, last 0.810; L 0.802–0.823). Old grid 0.78–0.80,
7/13 completions, teacher walk 0.034–0.038 m. The train split rises slightly (walk 0.829/0.832 against 0.789) while dev does not.
At σ 0.15 the KL region binds (55 rejected actor steps, `lr_mult` 0.5, none at σ 0.25 or 0.35). No rollbacks; guard rate peaks 0.053 (P),
0.033 (Q). σ is not the limit on the gated score.

**New evaluator.** `scripts/eval_review_tracker.py` evaluates a tracker save on the 500-case common native review matrix with its real
source states (clip frame `source_index + round(initial_reference/0.02)`, 30 s plus 75-tick tail, the review's fall criterion, the
save's gate), paired with `artifacts/claude/eval/graph-bal2x-full`. The zero tracker reproduces graph-bal2x-full bit for bit.
Noise floor: thread count alone changes survival in 4 of 50 cases.

| Physical falls of 100 | graph-bal2x | K 1581 + gate | L 1774 | M 1759 | Q 2000 |
|---|---|---|---|---|---|
| calm | 0 | 0 | 0 | 0 | 0 |
| wind | 31 | 27 | 33 | 56 | 42 |
| lateral | 39 | 27 | 26 | 24 | 25 |
| back | 58 | 62 | 61 | 58 | 52 |
| mixed | 100 | 100 | 100 | 100 | 100 |

**Findings.** (1) K 1581 + gate and L 1774 pass every condition on the real matrix (back +4/+3 of allowance 10; wind −4/+2; lateral far
better). (2) The 11 s walk proxy was a fair stand-in for lateral and back but **missed the wind regression of M 1759 (56 against 31)**
and understates Q 2000 (42): wind needs the full 30 s horizon. (3) Wind robustness falls as the gated policy trains longer from K
(27 → 33 → 42 → 56 for K 1581, L 1774, Q 2000, M 1759); M's back-push training did not help the back condition either (58 on the real matrix,
level). (4) Mixed does not discriminate (all 100/100; the trackers last 0.26–0.46 s longer than graph-bal2x).

**Adoption status.** L 1774 (or K 1581 with gate B) meets the old-grid bar, the back allowance, calm and lateral level, and wind, on both the
walk proxy and the real review matrix. M 1759 and, marginally, Q 2000 fail the wind check. Remaining: a consumer that runs a tracker save in the
control loop outside the evaluation scripts (none exists); a replicate of the L 1774 matrix at another thread count to size the
rounding noise on wind; deciding the final save between L 1774 (0.822 dense) and K 1581 + gate. Raw results: `night-20261127/review/full/*`,
`night-20261127/analysis/m-Q-*`.
