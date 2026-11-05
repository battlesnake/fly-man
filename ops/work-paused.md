# Archived pause — resumed 3 November 2026, 01:31 Europe/Tallinn

The user explicitly requested resumption. The pause below is historical and no
longer blocks project work. Follow current AGENTS.md and the latest progress.

At **2026-11-02 21:38 Europe/Tallinn**, the user asked to stop work while gaming.
Do not resume from an alarm or an earlier continuing-work instruction. Wait for
an explicit user resumption. This pause covers CPU as well as GPU project work.

The queued native CPU benchmark was cancelled before admission (supervisor
673449 received SIGTERM, session exited 143). AIRA confirms no Human Fly running
scopes or queued jobs. All GPU workers had already exited. Both
`human-fly-start.timer` and `human-fly-wrap-up.timer` are stopped and confirmed
inactive; their installed schedules remain available for resumption.

Saved state:

- Best qualified development candidate: `configs/readout-recovery-candidate.json`
  (supervised graph readout, back survival 7/10, established recovery 6/10,
  lateral jabs still 0/10). Original retained 300k and earlier input fit preserved.
- `readout-correlated-20261102` aborted at 53,248 optimized decisions. Its partial
  actor is unselectable and must not be resumed. Fault states/checkpoint saved.
- Training-collapse engineering qualification and actual 512→768 PPO resume
  smoke passed. One injected collapse count and optimizer/RNG state survive
  continuation. No new learning endpoint has run with this rule.
- `artifacts/recovery/readout-collapse-20261102/prerequisites.json` pins the
  prepared fresh 262k endpoint; it has **not started**.
- `scripts.probe_native_batch` is implemented but **has not run**. Its queue log
  is preserved; no native batch speed or parity result exists.
- See `docs/progress.md`, `ops/training-collapse-20261102.md` and
  `docs/recovery-learning-gaps.md` before choosing what to resume.

User clarification: the core goal is a feedback controller that keeps the body
stable and pursuing its objectives under unpredictable external disturbances.
Teacher resemblance and exact trajectory matching are secondary. Independent
GPU trajectory divergence is a concern to investigate, not something to excuse
as success or automatically attribute to teacher overfitting. Separate simulator
repeat sensitivity from controller robustness, judge bounded task errors and
physical recovery, and revisit exact preservation of a fragile calm gait as a
temporary development constraint rather than the final objective.
