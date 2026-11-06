# Current status — 6 November 2026, 08:06

**Robust phase-free walking is still unsolved.** All 27 matched fresh fits and
all 13,500 physical development trials are complete. There were no numerical
invalids and **no 30-second survivors**. No new motor controller is promoted.
The retained legacy recovery candidate and unopened final tests remain unchanged.

The completed comparison covers graph, MLP and GRU students, three initialization
seeds, and nested 16k/160k/1.6M teacher-row datasets. Every fit used 16,384 updates
and 1,967,150 target frames, shared normalization and the same physical inputs.
Every endpoint received the same 500 cases: 100 each calm, wind, lateral, back
and mixed disturbances. Cases share ten source families; they are not 13,500
independent starts. MLP/GRU are diagnostic controls; the main research motor path
continues through the fly graph.

At 160k rows, mean calm failure-free time spans **4.02–5.43 s for graph**,
**3.39–3.88 s for MLP**, and **1.91–2.18 s for GRU** across the three seeds.
Increasing graph data from 160k to 1.6M changes those means by **+0.38, −0.22,
−0.74 seconds**. More expert-state coverage has not given a consistent gain at
this fixed training exposure. This does not establish convergence, anatomical
wiring advantage, or that recurrence cannot help. Many disturbed runs fall
before the first push, so they cannot establish recovery ability.

Collection is closed: **1,920,250 admitted rows from 7,927 episodes**, zero
numerical failures and two excluded teacher-interface failures. The balanced
1.6M pack is complete. These are privileged expert-state sequences, not current-
student DAgger. Repeated rows and correlated trajectories are disclosed in the
saved audits; the earlier exact uniqueness audit covers only its measured prefix.

A static GRU sampler inspection found that 0.4% of sampled anchors begin supervised
prediction without past hidden-state context, while each evaluation resets memory.
That is a possible limitation of this recipe, not a demonstrated cause of falls.
Current-student coverage, teacher feasibility, optimization and memory initialization
still need to be separated. Null-graph production controls have not run.

**Finishing now:** saved third-seed16k replays, the final data-dose contrast and
a consolidated 27-model table are queued in one bounded CPU job. Eight other
15-clip comparison galleries are complete and visually inspected; see the
[replay index](run-viewer.md). They preserve full falls, force/load timing and
COM/momentum diagnostics. No physics is repeated for postprocessing.

The matched privileged teacher baseline remains active and incomplete. It uses
the same 500 physical cases but receives reference timing and poses. Its eventual
results are a feasibility control, not a fair phase-free architecture comparison.
A clearly labelled matched replay builder is prepared, not yet executed.

All training finished at 07:19:52 and GPU compute allocations were released.
The predictor series is stopped; residual production never launched. Existing
simulation, teacher, fly wiring checks and viewers work; navigation, movement
repertoire, swatter behavior and robust recovery remain unfinished. See the
[design review](design-review-20261106.md), [game slice](game-slice.md)
and [current ownership handoff](../ops/next-review-request.md) before continuing.
