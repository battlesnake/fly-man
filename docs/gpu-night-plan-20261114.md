# GPU night plan: 14 November 2026, 01:00–07:45 Europe/Tallinn

## Question

Can the T1 motion tracker learn from its reference input if that input is the
**tracking error** (reference minus the current pose) instead of the
reference frames themselves?

Why, from 13 November (`docs/gpu-night-plan-20261113.md`, "Night results"):
- **What breaks the walk.** With absolute reference frames as input, the
  reference layer's learned update drifts in a run-specific direction that
  degrades the teacher walk, and its reverse breaks it. Random weights twice
  as large are harmless.
- **Why.** An absolute input is never zero, so whatever direction the layer
  learns changes the policy's behaviour on every clip all the time,
  including the teacher walk it already does well.
- **What the change does.** With an error input:
  - The input is near zero on track, so the layer only acts when the body is
    off track.
  - What it can learn is a correction, which is what tracking needs.
- **Heading inputs.** These were z-scored with a clamp of 1e-2 on a bank with
  no heading spread, which amplified them 100× (to ±10). They become
  (cos d − 1, sin d) scaled by 0.1 rad.

## Run

- **Starting state:** graph-bal2x with a zero reference layer and a fresh
  critic (8 critic-only warm-up iterations). The 553 seed cannot be used: its
  reference layer and critic were trained on absolute inputs.
- **Settings:**
  - `--ref-mode error`, base lr 1e-6, reference layer ×300.
  - 512 worlds, 384 starts, dance_steps excluded, minibatch 1,024.
  - Saves every 5 minutes.
- **Tripwire (new).**
  - The trainer stops itself when more than 15 % of the last ≥100
    teacher-walk training episodes are lost. Healthy runs lose about 3 %.
    On 13 November this would have fired at about iteration 595, 15 minutes
    before any native evaluation could.
  - The orchestrator then rolls back to the latest save at least
    5 iterations before the trip whose rolling rate was at most 7.5 %.
  - It continues at a third of the reference rate, down to a floor of ×30,
    with at most 8 rollbacks.
  - Native teacher-walk losses still trigger rollbacks as before.
- **Native CPU evaluation:** the newest save only. Saves come every 5 minutes
  and an evaluation takes about 30 minutes; all saves stay on disk for later.
- **Admission:** a GPU stage queued for memory moves itself to the front of
  aira's queue (aira's own `--front` hint). On 13 November, 16 minutes of the
  window were lost queued.

## Success criterion (development bank)

Mean fraction excludes the teacher walk, as for the 12 November table.

Baselines:
- zero tracker: 2/13 completed, 0.554 mean fraction, 0.200 m;
- best absolute-input save: 0.596.

A save improves on the baseline only if:
- teacher walk stays at 100 %, and its marker error stays at or below 0.06 m;
- the development mean fraction is at least 0.62, or completions are at
  least 4/13;
- the mean marker error is no worse than 0.20 m.

No save is adopted otherwise.

## Daytime checks (CPU, 13 November)

- **Unit tests:** rollback-target selection, covering:
  - saves.jsonl margins;
  - the seed as a target when a trip comes right after a seeded start;
  - pruning of the save history on rollback;
  - first report wins between the tripwire and a native failure.

  The last two came from a Codex (Sol) review, which found two real bugs:
  - **Stale save history:** iteration numbers are reused after a rollback,
    so the history's old entries could qualify a new save that has the same
    number.
  - **Overwritten failure:** a tripwire firing after a native failure could
    overwrite that report and move the rollback past the known failure.
- **Dry run, tripwire forced:** absolute mode, seeded. It tripped, rolled
  back to the seed at ×300, then ×100, then ×33, and stopped cleanly.
- **Dry run, night settings:** the evaluator skipped the older save, and
  the native teacher walk held on the newest one.
- **CPU runs in error mode:**
  - Three iterations, then resumed for a fourth. The measured error spreads
    have median 0.10 and maximum 0.95.
  - The native evaluator rebuilds the same inputs from the checkpoint: the
    teacher walk held at 0.041 m.
  - The first actor update had KL 7.4. The same tiny configuration in
    absolute mode gives 6.4, so the jump comes from the 256-sample batch,
    not the error input; at 512 worlds absolute mode gave 0.40.
- **Final dry run:** error mode from scratch with the tripwire forced and
  the final code (result in progress.md).

## Launch

```
systemd-run --user --collect --unit hf-night-20261114 -p RuntimeMaxSec=72000 \
  -p Environment=PATH=/home/mark/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -p Environment=LD_LIBRARY_PATH=/usr/lib/wsl/lib -p WorkingDirectory=$PWD \
  -p StandardOutput=append:<night>/stdout.log -p StandardError=append:<night>/stdout.log \
  .venv/bin/python -m scripts.night_orchestrator --tier T1 --skip-gates 256,512 \
  --ref-mode error --ref-lr-scale 300 --save-minutes 5 --out <night>
```

To stop it, use `systemctl --user stop hf-night-20261114`, or create a `HOLD`
file in the night folder.

## Night log

- **01:00–01:12, first main run.**
  - The smoke stage passed in 70 s (3.8 GB).
  - The main run OOMed the 1.86 GB PyTorch cap at about iteration 8 with
    minibatch 1,024, and restarted at 512.
  - Speed was about 1,750 decisions/s, with no admission queue.
  - All clip episodes lost: 57 % at iterations 1–12, then 40–42 % at
    iterations 37–54. The absolute input stayed at about 47 % over 1,100
    iterations on 12 November.
  - The teacher walk then eroded (5 % → 15 %), and the tripwire fired at
    iteration 69. That trip was genuine.
- **01:12–01:24, a flaw in the tripwire.**
  - Each resume from save 44 tripped 5 iterations in (rates 0.19–0.22),
    at ×100, ×33 and ×30 alike, until the 8 rollbacks were used up. The GPU
    was then idle from 01:24 to 05:03.
  - **The cause:** on a resume all 512 worlds reset together. The first
    episodes to end are the quick failures, while successful walks last up
    to 1,500 ticks (about 47 iterations). The rate is therefore biased high
    for about 50 iterations after any start.
  - My checks missed this. The CPU dry runs forced trips, and on the first
    start (the plain walker) the bias does not show.
  - The usage limit stopped the 02:47 and 04:41 check-ins, so the stop was
    only found at 05:01.
- **05:03, relaunch** (`night-20261114b`):
  - The tripwire now ignores the first 50 iterations after each start
    (`--guard-warmup 50`).
  - Seeded from save 44, whose native teacher walk held and whose
    development mean fraction was 0.595.
  - Reference layer at ×100, minibatch 512.
- **05:07–07:29, relaunched run.**
  - The main run started from save 44 at ×100 and moved itself to the
    front of admission at once.
  - **Trip 1:** iteration 149 (rate 0.152). The run rolled back to save 94
    and continued at ×33.
  - **Trip 2:** iteration 157 (rate 0.194), 62 iterations after the
    restart. The run rolled back to save 112 and continued at ×30, the
    floor.
  - From save 112 the run reached iteration 325 with no further trip and
    stopped at the 07:29 deadline.
  - Speed was 650–1,100 decisions/s, about half of the 01:00 rate,
    because of other sessions' CPU load (load average about 88).
  - GPU memory peaked at 3.6 GB.

## Night results

The GPU was in use for about 2 h 50 min of the 6 h 45 min window: 01:00–01:24
and 05:03–07:29. It was idle from 01:24 to 05:03 (see above).

### Native evaluation, development bank

The mean fraction excludes the teacher walk. Completions include it (13
starts). The marker error is the mean over all 13 starts.

| Save (run, reference rate) | Completed | Mean fraction | Marker error | Teacher walk |
|---|---|---|---|---|
| Zero-tracker baseline | 2/13 | 0.554 | 0.200 m | held |
| Best absolute-input save (12 Nov) | — | 0.596 | — | held |
| 8 (first run, ×300) | 2/13 | 0.552 | 0.200 m | held, 0.038 m |
| 44 (first run, ×300) | 2/13 | 0.595 | 0.203 m | held, 0.037 m |
| 49 (first run, ×30 after rollbacks) | 2/13 | 0.596 | 0.204 m | held, 0.038 m |
| 58 (relaunch, ×100) | 2/13 | 0.592 | 0.203 m | held, 0.038 m |
| 94 (relaunch, ×100) | 3/13 | 0.592 | 0.203 m | held, 0.037 m |
| 199 (relaunch, ×30) | 3/13 | 0.594 | 0.206 m | held, 0.037 m |
| 325 (relaunch, ×30) | 2/13 | 0.567 | 0.204 m | held, 0.036 m |

On the training bank, saves 58, 94, 199 and 325 completed 4, 4, 5 and 3 of
25, with mean fractions 0.591–0.596. The teacher walk held on every save, at
0.037–0.040 m.

**No save meets the bar, and none is adopted.**
- Mean fraction: at most 0.596 against the required 0.62.
- Completions: at most 3/13 against 4/13. The third completion in saves 94
  and 199 is one tai_chi start that already reached 0.98 in save 58, so it
  is within noise.
- Marker error: 0.203–0.206 m, slightly worse than the 0.20 m bound.

### Reading (corrected the same day after a code-and-data review)

The first version of this section said that learning stalled because the
updates were too small (KL about 3.5e-4), and it proposed a higher base
learning rate. That was wrong. The review's scripts are in
`~/tmp/human-fly/claude/ideas-scratch/critic/`.

- **The error input fixes the stability problem.** Every evaluated save
  kept the native teacher walk at 0.036–0.040 m. On 13 November, the
  absolute input's save 598 tripled that error to 0.130 m. The native check
  is 10 s (`eval_tracker --walk-seconds` default), not 20 s as stated
  earlier.
- **There is no real tracking gain.**
  - Per development start, ticks before loss agree within ±3 ticks between
    the zero tracker and every save on 11 of the 12 non-walk starts.
  - One start, tai_chi@0.67, goes 32 → 55–56 → 33 ticks. It carries +0.034
    of the +0.041 gain in mean fraction.
  - On training rollouts the pooled clip lost-or-fell rate stayed at
    0.68–0.71 in every 25–50-iteration window. The apparent drop in "all
    episodes lost" (57 % → 44 %) comes from the start-up reset transient
    and the episode mix: the teacher walk takes 74–83 % of training ticks.
- **The KL early stop was binding.** The logged KL was diluted.
  - It is summed over the actor minibatches that ran but divided by all
    128 minibatches, the critic's included (`gpu_tracker.py` stats `k`).
  - The Adam step counters in the saves show only 2–3.5 actor steps per
    iteration. Undiluted, the KL per iteration is 0.038–0.046, so one step
    already spends the 0.02 budget at ×100.
  - The steps that ran look like noise: Adam |m|/√v is 0.13–0.17, near the
    pure-noise level of about 0.18, and consecutive reference-weight deltas
    have cosine −0.02 to 0.05.
  - A higher learning rate would not help.
- **The controller latches off the walk.** On a clip start, graph-bal2x
  falls into a fixed, saturated co-contraction pattern within about 10
  ticks:
  - only about 6 % of the 138 groups respond to their input, against 33 %
    on the teacher walk;
  - 13 of 20 starts settle into the same 71-on/67-off pattern.

  "Lost" episodes are falls in progress: with the loss limit off, 17 of 21
  zero-tracker training starts fall, 6–16 ticks after the recorded loss.
  An additive input before the encoder tanh, and exploration noise in
  pre-tanh space (σ 0.05), barely move the controls in these states.
- **The tripwire's window is too short for its noise.**
  - In error mode the training teacher walk is lost in 7–9 % of episodes,
    not the 3 % assumed, so 15 % over 100 episodes is about 2.5σ.
  - On replay of the logged metrics, a 300-episode window removes all
    three false trips (14a iteration 69, 14b iterations 149 and 157). It
    still catches the 13 November collapse, at iteration 604.

### Candidates for the next night (not yet planned)

Ranked by a review; the details are in `docs/progress.md`, 14 November
13:30 entry.
1. **Observation clamp ±3 instead of ±10** (`common_students.py`
   `normalize`). With no training it measured 4 → 6 of 21 survivals with
   the loss limit off, and the walk held at 0.047 m. It needs the
   disturbance matrix first, because it changes the retained controller.
2. **Give the reference authority after the saturations:**
   - inject it after the encoder tanh;
   - add a zero-initialised excitation-space head;
   - freeze the base;
   - explore in excitation space.
3. **Accumulate gradients over the full rollout, one step per epoch,**
   with a full-batch KL check, and fix the KL logging.
4. **Rebalance starts:** the teacher walk takes about 20 % of ticks
   instead of about 80 %.
5. **Tripwire:** a 300-episode window, rollback eligibility tied to the
   threshold, and no rate cut on a trip.
6. **Paired evaluation:**
   - time to fall per start on a denser start grid;
   - re-score every save by day.
