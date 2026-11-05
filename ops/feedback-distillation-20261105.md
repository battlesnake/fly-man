# Fresh walking feedback distillation, 5 November

Prerequisite: the separate actual-sensing adapter qualification and eight matched
quaternion teacher controls have passed. This method uses fresh feedback teaching
data in the actual quaternion body. It does not resume any failed actor or claim
that the requested normal/sport/dance/martial repertoire is learned. Walking is
the first physical skill; other categories remain required subsequent work.

Keep the existing phase-free 2304-input graph actor and physical normalizer.
Initialize only from the sealed fresh `free-mocap-data-20261104/initializer.pt`
SHA `7d09e39d4ccd568f295bfa7b6fd28e4f25722e16cba5df48882fc1b82250365d`.
All learned muscle commands still pass through the graph. The released teaching
network may use references; the student observes physical state, skill, velocity
and desired rate only. No phase, teacher target or cycle wrapping enters student
observations. This is supervised physical pretraining, not the later task-only
stage; that later stage must remove all teacher/reference losses.

## First, qualify and collect the teaching bank

Sixteen training starts: teacher seeds 20–35, saved index 100. Each runs six
seconds of actual quaternion feedback teaching plus at most 1.5 s after a fall.
Even seeds are calm; odd seeds receive one seeded horizontal pulse on a humerus
or thoracic body, 20–40 N, .10–.20 s, starting 1–2.5 s after reset. Pulse times
are rounded to the 20 ms control grid and every actual applied force is recorded.
Generator seed is `5200+episode_seed`. No reference speed change in this first
walking feasibility bank; do not claim it teaches varying-speed mocap skills.

Per-episode admission: finite native physics, no fall through six seconds,
pelvis height always at least .65 m, at least 4.2 m forward progress, and final
lateral displacement within .75 m. Require at least 12/16 admitted, including
7/8 calm. Preserve every failed episode but exclude it from the teaching bank.
A short action label/error improvement is not sufficient. No teaching actor
queries or step poses may come from the old scalar simulation. Reuse the verified
mixed-time teacher measurement adapter; observer shadows do not drive physics.

Before collection verify the new wrapper's exact full-state/cache reset, a real
20 ms step against the qualified stepper, physical-input clock independence and
the seeded force's actual native state effect. Engineering decisions are counted
separately and their states never seed production. Validate force/time records,
normalizer/hash provenance and no root assistance. Maximum production collection
is 6,000 decisions; no optimizer in this stage. CPU 4 GiB, one math thread,
900/960/1020-second runtime/outer/AIRA limits. Stop on numerical failure, preserve
its prefix, and do not admit it by treating it as an ordinary fall.

## Conditional fixed distillation endpoint

Only if the bank passes, qualify a separate supervised learner's actual optimizer
and RNG continuation, graph-dependent output and physical-only observations.
Use action and excitation losses with the existing equal leg/upper-body weighting,
Adam 3e-5, batch 128, gradient norm cap 1, encoder and decoder trainable, graph
weights fixed. Do not impose the old teacher encoder's hidden-state targets.
Exactly 4,096 total updates: 2,048 on admitted teacher episodes, then one fixed
learner-state collection and 2,048 on a 50/50 mixture of old and new admitted data.
No intermediate selection. The 2,048 checkpoint is used only for the predeclared
data-aggregation stage, not to choose a controller by development performance.

Learner-state collection uses the same 16 training starts, two-second student
episodes plus complete bounded fall tails. Consider snapshots at .3/.7/1.1/1.5 s
only while not fallen. From each snapshot, run the teacher for 1.5 s, with up to
1.5 s fall aftermath. A branch contributes labels only if it stays finite and
upright (height >=.65 m, no fall), progresses >=.9 m forward and ends within .5 m
of its initial lateral position. Keep the actual visited state and measurement
cache; do not reset to a reference pose. At most 64 branches, 9,600 decisions;
student collection at most 2,800. Combined teacher/student/branch maximum 18,400
production decisions (<20k). Save rejected branches and physical count ledger.
If no qualified corrections exist, stop the method and report insufficient data;
do not silently change its mixture or continue fitting unsafe labels.

Before fitting, measure the fresh initializer on eight excluded training starts
(seeds 40–47/index 100), six seconds each with full fall tails. Only the complete
4,096 endpoint receives matched physical review. Require at least 6/8 calm
admissions and no reduction from the measured initializer count, zero new invalid
physics; use the same height/progress/lateral criteria. Then assess eight matched
mild-pulse cases. These are development gates for further investigation, not
promotion or robust recovery. Longer endurance/strong-push/repertoire gates remain.
Both retained pins and all unopened final tests stay unchanged.

Estimated CPU execution after engineering: about 10–25 minutes for collection
and fitting, based on the measured teacher control's ~70 decisions/s; the student
and fit costs remain unmeasured. Use bounded segments and exact optimizer/RNG
restoration on ordinary deadlines. No failed endpoint may resume. GPU is optional
and not needed for preparation; before any CUDA launch verify current authorization,
time/VRAM monitoring and pacing. The gaming hold lasts until 01:00 Tallinn.

Root: `artifacts/repertoire/feedback-distillation-20261105`. No production fit or
data aggregation is claimed until its actual reports exist.
