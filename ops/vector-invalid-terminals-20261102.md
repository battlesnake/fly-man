# Explicit numerical-failure terminals for a new vector pilot

The first force-cued PPO attempt stopped before its declared endpoint: one world
became non-finite after 65,296 returned decisions, with 61,440 optimized. Preserve
that incomplete branch. Its fault has no pre-state, so do not claim a root cause
or silently resume it under different dynamics semantics.

Before another vector learning endpoint, port the already explicit native
numerical-failure convention to the batched collector. Default remains abort.
Only an opt-in mode may treat a non-finite physical state or generalized speed
above 1,000 as an absorbing failure. Save the downloaded pre/post batch, clocks,
actions, applied controls/wrenches, current episode records and causal cue first.
Return the last finite actor and critic observation for that world, reward -20,
terminated=true and truncated=false. Do not bootstrap or propagate GAE through
that terminal. Reset it explicitly before another step; never replace NaNs with
zeros or pass invalid mechanics into the policy. Other worlds continue unchanged.

Buffer overflow, clock errors, non-finite clocks and invalid policy actions still
abort globally. These can indicate an infrastructure problem rather than an
unstable physical episode. Limit accepted numerical-failure terminals to **three
across all checkpoint segments**, with a fourth aborting. Every attempted pulse
on an invalid interval is labelled attempted, not added to measured valid impulse.
Separate control decisions, valid physical transitions, physical falls and
modeled numerical-failure terminals in logs, reports and checkpoint state.

Verification: pure per-world failure classification, exact held terminal inputs,
termination/GAE boundaries, limit persistence, and fault provenance. An actual
four-world GPU test must inject a non-finite state into one world, verify the
other worlds remain finite, prove the invalid row never enters measurements or
inference, and demonstrate a clean isolated reset followed by valid stepping.
Also exercise default abort and overflow/clock refusal. Preserve daytime pacing,
the aggregate VRAM monitor, pinned physics settings and ordinary valid behavior.

Only after these checks, a **new** 131,072-control-decision pilot may start from
the zero force-cued initializer with the same original impact settings and the
explicit terminal option. It must have a distinct output directory and manifest;
do not resume the aborted 61,440 checkpoint. Evaluation still rejects invalid
native trajectories. Keep legacy and predeclared force-cued recovery gates. No
intermediate selection, final-test exposure or automatic promotion. This makes
failure accounting usable for learning; it is not a repair of the simulator.

Run qualification separately with `scripts.run_vector_terminal_pilot --qualify-only`.
The daytime supervisor keeps its existing **30-minute per-job cap**. The fresh
131,072-decision training target may therefore require explicitly verified
checkpoint segments, retaining optimizer/RNG and cumulative numerical-terminal
count, with fresh physical episodes at a segment boundary as already declared.
Do not relax time limits or reuse the earlier aborted actor. The first attempted
combined launcher was refused before starting any worker because it was not a
registered paced entry point; its proposed duration also exceeded the per-job
cap. Split the stages and register only the inspected pacing-aware entry points.
