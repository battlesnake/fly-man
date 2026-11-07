# Movement repertoire and transitions: first acquisition pilot

The user requested this separate approach on 7 November afternoon: learn useful
movements at different speeds, learn physical transitions, then learn to deploy
them for stability and game mobility. The unfinished 100k task baseline remains
unchanged at its ordinary-deadline checkpoint. It is not a pretrained repertoire.

Start with five ground-travel intentions: stop/brake, forward, backward, left and
right travel. Moving targets are .25/.5/.75 m/s; .35/.65 are prospective evaluation
interpolation targets. These names refer to fixed world axes. They do not certify
side-stepping with a fixed facing direction, a particular gait, turning, dance,
sport or martial arts. Those remain later repertoire extensions. Actual speed is
measured from COM motion, never inferred from a playback-rate parameter.

This first pilot uses task-conditioned acquisition, not failed teacher labels or
retargeted poses as executable muscle demonstrations. Existing broad mocap
learners acquired 0/14 tested motions and their contact/dynamics audit showed
large reference residuals. The reference-speed teacher also failed braking.
Those completed experiments are not repeated. Public references and their
provenance remain available for a later physically validated motion prior.

## Fixed proposed learning endpoint

One fresh graph SAC endpoint: 131,072 new learning transitions, 512 warmup then
130,560 updates, batch16, 50k replay rows, physical cap655,360 including 75-step
excluded full-fall tails. Seeds71107201..205 for actor/critic/behavior/replay/reset.
No inherited, rejected or engineering weights. Reuse the unchanged qualified CPU
graph, native body, raw inputs/normalization, 138 muscle groups, SAC math and task
reward. This is a curriculum hypothesis, not an optimizer or graph-wiring study.

The first65,536 transitions use constant velocity goals, balanced over13 episode
start conditions (one stop plus four directions times three speeds). Subsequent
episodes use multiple commands within the SAME physical episode. A first .2-
second hold is followed by a quintic velocity ramp, then two seconds at its
destination. Ramp lengths bound requested acceleration to .6m/s². This does not
prove dynamic feasibility or constrain actual body acceleration. Commands change
without resetting qpos/qvel, activation, contact solver, measurement or fall state.
Program clocks are recorder metadata only; actor input remains current physical
state and current velocity command, with no teacher phase or future force.

An episode crossing the65,536 boundary retains its original program until its
physical termination or30s truncation, including across checkpoints. No learning
weight is selected there; the stage boundary is fixed before learning and is not
a claim that acquisition succeeded. Record actual per-goal rows, scheduled versus
reached ramps and pre-transition falls. More balanced episode starts do not imply
balanced learning exposure. No perturbations in acquisition; recovery is later.

Current reward already measures commanded COM velocity, upright/height, falls,
effort and excess whole-body angular momentum. Arm/trunk counterrotation remains
available; internal arm motion is not whole-body braking. Ground contact supplies
external force. No new root assistance, direct joint torque or hand contact model.
All learned muscle commands continue through the fly graph.

## Engineering admission and resources

New code must establish deterministic program identity, bounded ramps, current/
actual-next command alignment, no plant resets at switches, and exact disk restore
in the middle of a ramp. Reuse old passed graph/SAC/replay checks; do not repeat
their physics. A bounded new integration probe uses discarded fresh weights and
<=160 learning transitions, <=300 excluded fall-tail steps and <=12 updates.
It must localize mismatches and preserve all partial costs/failures. Production
requires passed new checks and real zero-work CLI/resume routing, unchanged old
prerequisite hashes, motor pins and closed final tests.

CPU only: one Torch/BLAS thread,6GiB, CUDA hidden, bounded AIRA. Production segments
<=900 learner/960 worker/990 AIRA seconds, with a30-minute service bound including
queue and an exact-owner generic watcher. Daytime modest CPU work is explicitly
authorized by the user's request; desktop load remains modest. Night work respects
08:15/08:25/08:30 closure. This method does not admit GPU use; the failed pacing
gate is not reinterpreted. Scratch is under/home/mark/tmp/human-fly.

Resume only the SAME fixed endpoint after verified normal exit, artifact/source
checks and exact native/program/optimizer/replay/RNG restoration. Failed/signalled
or incomplete results cannot resume. Do not overlap another owner. No automatic
fresh retry or budget extension. Record queue time separately from computation.

## Physical admission and subsequent balance learning

At the fixed endpoint, declare the full evaluation adapter before any evaluation
physics. Use100 paired30s cases per each of the five movement families plus100
transition cases, ten development source families40..49, per-family speed strata
and held-out .35/.65 targets. Preserve full falls and numerical invalids. Report
survival/RMST, actual velocity error, displacement, heading change, COM/momentum,
foot clearance/load timing and transition settling time. A completed command ramp
is not a successful transition. No final tests or motor promotion from rewards.

Proposed acquisition gate, to seal with that adapter: at least80/100 horizon
survivors in EACH family and transitions; zero numerical invalids; moving-target
terminal-five-second mean velocity-vector error<=.15m/s in at least80/100 cases,
and stop speed<=.10m/s in at least80/100. Report source-cluster intervals rather
than treating100 cases as100 independent source families. These are development
acquisition thresholds, not proof of robust disturbance recovery.

Only a complete physically admitted repertoire can seed a separate balance-
selection stage. That stage will learn when/how to choose or modulate skill
commands from body/contact state, retain graph-only muscle output, end any future
imitation losses, and use unpredictable pushes. Compare against direct task
learning and matched extra walking exposure before attributing gains to diversity.
The current baseline is incomplete; no matched transfer comparison is claimed.

Research basis: [DeepMimic](https://xbpeng.github.io/projects/DeepMimic/index.html)
combines motion examples with task objectives and multiple skills;
[KINESIS](https://arxiv.org/html/2503.14637v2) demonstrates diverse muscle motion
imitation and subsequent tasks on different bodies. Neither supplies a qualified
controller or resource estimate for this700-muscle fly-graph experiment.

## Preserved engineering failure and narrow repair

The first qualification passed all seven new tests, then stopped after ONE native
decision and ZERO updates: the engineering harness numbered its fresh replay
episode11, violating the existing replay's required episode0 start. The original
report, single recorded transition/state, console, exit1/scope and original
changed sources remain under mobility-curriculum-20261107 and its runtime receipt.
Scope9.430882s, peak3,010,043,904bytes; no production actor existed.

The repair starts engineering replay/program episode0 on its DIFFERENT fitting
source/index, keeps the same algorithm and program rules, and uses fresh discarded
initialization. It does not repeat the executed episode11 decision or reuse failed
weights. Passed tests are reused with exact unchanged test/curriculum/recorder
hashes; the run module changes only its qualification output path. Remaining
native/CLI checks write mobility-curriculum-20261107-repair1. Preserve any new
failure; no automatic production retry. Total engineering cost must include the
original one decision as well as the repair's measured work.
