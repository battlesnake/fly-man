# Wind, point pushes, and recording full falls

Implemented on 2026-10-29 following the user's review. The unchanged 100k graph
is tested with physical disturbances; a separate small teacher-query refinement
uses perturbed states. These are CPU jobs with bounded AIRA scopes and continuous
zero-VRAM monitoring. The original benchmark and checkpoint remain intact.

## Forces

The [diagnostic matrix](../configs/balance-diagnostics.json) contains calm, wind,
both shoulders, upper-back pushes, and a chest push directed backward. All force
vectors are world XYZ: X is the current straight walking direction and Z is up.
Anatomical application points follow the rigid upper body. Force and equivalent
COM torque are held for each 20 ms control interval; physics substeps remain 2 ms.
Torque is `(application point − body COM) × force`. The shoulder positions are
approximate surface points 18 cm either side of thoracic1; they are not a new
collision model or an independently actuated shoulder joint.

The model's measured total mass is **60.2193 kg**. The previous pelvis test was
20 N for 0.1 s, or 2 N·s. Current diagnostic pairs use 100 N × 0.1 s and
20 N × 0.5 s, both **10 N·s**, to separate force duration from total impulse.
There is also a 20 N × 1 s upper-back shove, **20 N·s**. These are external forces,
not instantaneous velocity changes. The floor and controller affect the response.

Gentle wind is a seeded, correlated horizontal force at thoracic7, capped at
**5 N**, with 0.6 s correlation time and a 0.5 s startup ramp. Its pre-clipping
stationary scale is cap/3 per horizontal axis. This is an artificial disturbance
model, not aerodynamic simulation. No noise is added to the reference poses or
observations. Exact forces, application points, wrenches, actual impulse, noise
seed and resolved configuration accompany each episode.

The [training configuration](../configs/balance-training.json) keeps gentle wind
and samples no push or a **3 N·s** shoulder/back/chest push. Durations are 0.06,
0.3 or 0.6 s, with different start times and directions. Its randomization is
independent of teacher/student action selection. Wind/push data is mixed with the
original training corpus. This first refinement is supervised teacher-query
imitation, **not RL**. The teacher gives feedback actions for the disturbed state;
the student is not simply replaying a fixed motion. Improving broad recovery still
requires measured evaluation and potentially balance-oriented RL objectives.
The 3 N·s value is the configured full pulse; an episode that terminates during a
push receives less. Per-step saved force arrays establish the actual applied impulse.

## Continuation and fall evidence

The ordinary evaluator still stops at the original **0.06 pose-error threshold**.
Diagnostic continuation records that first crossing separately and lets the same
controller continue acting. A physical fall is recorded when pelvis/sacrum/skull
contacts the floor, or when pelvis height stays below 0.55 m with trunk upright
cosine below 0.5 for 0.24 s. These are explicit diagnostic criteria, not universal
definitions of falling. Contacts are sampled at control steps.

Selected clips retain **1.5 s after the detected fall**, showing impact and
aftermath. Calm endurance diagnostics run up to the existing 30-cycle horizon;
disturbed diagnostics observe 12 s, extending only to finish an already detected
fall's aftermath. Finite state checks and wall timeouts remain active. A simulator
clock reset/jump stops recording at the last valid state with an explicit invalid
transition event; it must never appear as a recovery. Simulation beyond a tracking failure is excluded from original
benchmark completion rates. The rigid upper body and simplified collision set
limit the realism of arms and torso during falls.

The two calm continuations are bit-identical to the saved original qpos, qvel,
activations, actions and pose errors up to their old stopping points:

| Seed | Original tracking failure | Physical floor-contact fall | Recording ends |
| --- | ---: | ---: | ---: |
| 102 | 24.34 s | 25.26 s | 26.76 s |
| 104 | 13.58 s | 14.80 s | 16.30 s |

Both starts survived the 20 N × 0.5 s back shove through the 12 s observation
limit; both fell under the equal-impulse 100 N × 0.1 s jab. All tested 10 N·s
shoulder cases fell within that limit. These are two development starts, not a
robustness estimate. [All results](../artifacts/balance/baseline/results.json),
[prefix reproduction](../artifacts/balance/baseline/prefix-check.json), and
[force/fall validation](../artifacts/balance/baseline/validation.json) are saved.

## Reproduction detail that mattered

The first batch accidentally used one policy CPU thread instead of the original
two. Its calm seed 102 crossed the threshold at 4.72 s rather than 24.34 s, and the
mandatory exact-prefix check rejected the batch. Repeating with two threads
reproduced both original prefixes exactly. This exposes sensitivity to numerical
execution details and long closed-loop trajectories. Pin thread count as well as
checkpoint/backend/seeds; do not treat the rejected batch as a matched comparison.
Student CLI evaluation now defaults to the selected benchmark's two threads;
teacher/baseline defaults remain one. Explicit overrides are recorded.
It remains under `artifacts/balance/baseline-thread1-prefix-failed` for diagnosis.

A stronger shoulder test of the refined policy triggered MuJoCo's automatic
numerical reset during a fall. The saved-timestamp validator rejected that batch.
The recorder now detects clock jumps immediately, discards the invalid transition,
and retains only the valid prefix. The rejected batch remains under
`artifacts/balance/wind-pilot-clock-reset-rejected`. Training collection also aborts
on clock jumps rather than accepting labels from a silently reset simulator.

Point-force rendering follows the native
[MuJoCo connector API](https://github.com/google-deepmind/mujoco/blob/main/include/mujoco/mujoco.h).
Arrow tips mark application points, directions follow force vectors, and lengths
are illustrative rather than a linear force scale. The exact magnitude and pulse
duration are shown separately.

## First learning result

Twenty-four disturbed teacher-query episodes supplied **11,002 labels**, covering
every configured training push/no-push choice. They were added to all 46,497
previous training rows. A separate 105k checkpoint continued the 100k model for
5,000 updates, batch eight, learning rate 5e-5. On paired development seeds
100–109, original-threshold 11.70 s completion changed from **6/10 to 8/10 in calm**
and **4/10 to 5/10 with wind**. Mean durations changed from 9.00 to 10.60 s and
8.67 to 9.51 s respectively. These are small development results, not a new held-out
test or a controlled attribution of improvement to disturbance data.

The [paired results](../artifacts/imitation/graph-wind-pilot/paired-development-results.json)
and immutable `checkpoint-105000.pt` are saved in `artifacts/imitation/graph-wind-pilot`.
The original selected checkpoint remains in place. More updates alone previously
regressed performance; retain paired physical evaluation when continuing this work.
