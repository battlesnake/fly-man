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
