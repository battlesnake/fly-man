# GPU night plan: 13 November 2026, 01:00–07:45 Europe/Tallinn

## Question

Can the T1 motion tracker learn to use its reference input without losing the
walking skill?

On 12 November:
- At lr 1e-6 with the reference layer at ×30, the run held the teacher walk
  but stayed at the zero baseline. The reference layer's mean |w| reached only
  7e-4.
- At lr 3e-6 with the reference layer at ×100, the run lost the teacher walk
  within 15 minutes.

That second change raised both the base rate and the reference rate, so it
did not show which one broke walking. The afternoon diagnosis (results §14)
found that the clip references are ground-consistent to within 1–2 cm, apart
from dance_steps. Floating does not predict tracking loss, so the failure is
a learning problem, not one of infeasible references.

## Run (one variable)

- **Starting state:** resume from the 12 November 04:31 state (iteration 553,
  lr 1e-6, reference ×30). Its value estimate is already trained, and its save
  kept the native teacher walk (0.039 m).
- **The one change:**
  - The base rate stays at **1e-6**.
  - Only the reference layer speeds up: **×300**, a rate of 3e-4.
- **Other settings:**
  - 512 worlds; 384 reference-state starts.
  - dance_steps is excluded: it floats up to 7 cm and sinks up to 9 cm into
    the floor.
  - Minibatch 1,024.
- **Gates:** skipped. They passed on 12 November with the same code: 512
  worlds gave 1,099 decisions/s at 2.95 GB, and Gate B passed.
- **First stage:** a three-iteration **actor smoke stage** with the actor
  updating from iteration 1. A CUDA out-of-memory there halves the minibatch.

## Guards (new since 12 November)

- **Teacher-walk rollback.**
  - Each save is evaluated natively, training bank first.
  - If a save loses the teacher walk, a STOP file ends the run after its
    current iteration.
  - The orchestrator then moves later saves aside, resumes from the last save
    that held (its `ppo-<iteration>.pt` snapshot) and divides the reference
    rate by 3: ×300, then ×100, then ×33.
  - It allows at most three rollbacks.
  - The CPU dry run exercised the flag, the STOP, the move-aside, the
    restore and the resume.
- **Out-of-memory restarts:** a CUDA out-of-memory halves the minibatch
  instead of the learning rate. Other failures halve the rate, as before.
- **Unit environment:** checked during the day without CUDA. The unit sees
  `aira` on its PATH and `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.

## Success criterion (development bank, against the zero baseline: 2/13 completed, mean fraction 0.554, 0.200 m)

A save improves on the baseline only if:
- teacher walk stays at 100 %;
- the development mean fraction is at least 0.62, or completions are at
  least 4/13;
- the marker error is no worse.

The bar is above the noise band of the 12 November saves (0.55–0.60). No
save is adopted otherwise.

## Launch

```
systemd-run --user --collect --unit hf-night-20261113 -p RuntimeMaxSec=72000 \
  -p Environment=PATH=/home/mark/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -p Environment=LD_LIBRARY_PATH=/usr/lib/wsl/lib -p WorkingDirectory=$PWD \
  -p StandardOutput=append:<night>/stdout.log -p StandardError=append:<night>/stdout.log \
  .venv/bin/python -m scripts.night_orchestrator --tier T1 --skip-gates 256,512 \
  --ref-lr-scale 300 --seed-ppo /home/mark/tmp/human-fly/claude/night-20261112/main-t1/ppo-0431-lr1e-6.pt \
  --out <night>
```

The unit waits until 01:00. To stop it, use `systemctl --user stop
hf-night-20261113`, or create a `HOLD` file in the night folder; no further
GPU stage then starts.

## Night results (13 November; power cut at 01:43)

- **Start.** The actor smoke stage passed (3 iterations, 3.6 GB VRAM). Memory
  admission on the shared aira slice cost 16 minutes: 10 for the smoke stage
  and 6 for the main run, even after moving it to the front of the queue by
  hand. The main run started at 01:17 from iteration 553 at 885–970
  decisions/s and 3.7 GB.
- **Power cut at 01:43,** after 26 minutes (iterations 554–624). The machine
  came back at 13:05, after the window. The only save is iteration 598.
- **The reference layer alone breaks walking.** In training, teacher-walk
  episodes lost:

  | Iterations | Teacher walk lost | Mean reference \|w\| |
  | --- | --- | --- |
  | 555–590 | 0–7 % | 0.0007 → 0.0018 |
  | 595 | 29 % | 0.0019 |
  | 605 | 57 % | 0.0021 |
  | 620 | 82 % | 0.0024 |

  The healthy rate on 12 November (×30) was about 3 %. The base rate was 1e-6
  throughout, so the faster reference layer is the cause; this answers the
  night's one-variable question.
- **Native evaluation of save 598 (CPU, afternoon):**
  - Training bank: 4/25 completed, mean fraction 0.617. The iteration-553
    seed: 2/25, 0.597.
  - Development bank: 3/13, 0.618, 0.205 m. The seed: 2/13, 0.595, 0.202 m.
  - Excluding the teacher walk (the earlier metric), development is 0.586
    against the seed's 0.561 and the best 12 November save's 0.596: within
    noise, below the 0.62 bar.
  - The teacher walk still completes, but its marker error tripled
    (0.040 m → 0.130 m on the training bank).
  - Not adopted.
- **The direction of the update, not its size, broke the walk.** I swapped
  only the reference layer of the iteration-553 tracker and ran a 20 s native
  teacher walk:

  | Reference layer | Walk | Marker error |
  | --- | --- | --- |
  | 553 as trained | held | 0.040 m |
  | random, mean \|w\| 0.002 / 0.004 | held / held | 0.046 / 0.039 m |
  | 553 + the ×300 update, input columns shuffled | held | 0.038 m |
  | 553 + the ×300 update (save 598) | held | 0.130 m |
  | 553 − the ×300 update | lost at 25 % | — |

  Random weights twice the size are harmless. The learned update is a
  specific direction that degrades the walk, and its reverse breaks it.
  - The two runs' updates from iteration 553 are nearly orthogonal:
    cosine 0.035 (12 November ×100 at lr 3e-6, against 13 November ×300).
    Shuffling the input columns gives cosines below 0.005.
  - Each update is low-rank: five singular values carry 90 % of it.
  - Conclusion: each run drifts in its own direction, and that direction
    harms the walk.
