# Mocap learning diagnostics, 4 November evening

The broader-exploration endpoint is now **complete and rejected** too. After
4,096 warmup updates and 262,144 optimized native decisions, it completed 0/14
trained motions; median relative-marker RMS was 29.90 cm versus the initializer's
29.70 cm. All 32 review trials and recorded fall tails remained finite. This
combined larger-exploration/larger-budget test did not establish learned skills.

[Broader-exploration physical gallery](../artifacts/repertoire/broad-mocap-20261104/development/viewer/index.html)
· [Review](../artifacts/repertoire/broad-mocap-20261104/development/report.json).
All 32 clips passed software-browser checks; walking, dance and right-jab fall
screenshots were inspected. The retained controllers remain unchanged.

The new quaternion-root seven-motion endpoint completed all65,536 optimized decisions, but **none of its14 trained-motion trials completed**. Median relative-marker RMS rose from29.70cm to32.81cm. The retained walking/recovery controllers are unchanged. All32 review trials, including full falls, remained numerically finite.

[Physical replay gallery](../artifacts/repertoire/free-mocap-20261104/development/viewer/index.html) · [Full review](../artifacts/repertoire/free-mocap-20261104/development/report.json)

## Current reference mechanics

The diagnostic sampled three training phases per motion at nominal speed. These are instantaneous inverse-dynamics requirements for the prescribed trajectory, not measured shove forces. Internal muscles cannot directly supply a floating-root force. A real controller must adjust motion/contact forces instead of matching these targets exactly.

| Motion | Median missing root force (N) | Median missing root torque (Nm) | States with no contact | .30s marker error, uniform → fitted activation (cm) |
|---|---:|---:|---:|---:|
| walk | 554.2 | 294.6 | 1/3 | 31.3 → 33.4 |
| side_left | 533.1 | 35.4 | 1/3 | 13.9 → 23.5 |
| side_right | 585.4 | 37.9 | 2/3 | 21.7 → 23.3 |
| basketball | 705.4 | 40.5 | 3/3 | 17.5 → 21.3 |
| dance_steps | 876.5 | 280.3 | 2/3 | 39.1 → 39.6 |
| jab_right | 332.1 | 102.0 | 0/3 | 15.6 → 21.6 |
| stance | 451.4 | 124.7 | 0/3 | 25.9 → 27.5 |

Matched holds used the same fixed excitation for.30s and changed only activation at reset. Fitting worsened tracking in20/21 cases. Only1/21 individual-muscle solves and0/21 grouped solves reached their strict convergence tolerance within60 iterations. These fits are **not admitted as teaching labels**; their results do not prove optimal muscle authority.

The force calculation passed an independent native forward/inverse check (maximum generalized-force disagreement4.78e-11). Trying frozen height offsets−5/−2/0/+2mm left median best-case root-force mismatch541.68N. No reference was modified. This supports a contact/dynamics mismatch but does not identify the sole cause of failed learning.

[Audit and630 native diagnostic decisions](../artifacts/verification/free-mocap-reset-audit-20261104/report.json) · [Calibration](../artifacts/verification/free-mocap-reset-audit-20261104/inverse-calibration.json). The affine force/inverse-force interpretation follows [MuJoCo’s computation reference](https://mujoco.readthedocs.io/en/stable/computation/).

## What the broader-exploration test established

The separately declared [broader-exploration pilot](../ops/broad-mocap-learning-20261104.md) started fresh, changed action std.04→.20 and used262,144 decisions. It tested whether larger exploration and more experience could discover feasible deviations under the existing soft motion objectives. It did not fix the references or use the rejected static activations. The physical admission gate failed. Neither rejected endpoint may be resumed or used for intermediate selection.

A learning-budget comparison is useful without importing another system’s performance claim: [MuscleMimic](https://arxiv.org/html/2603.25544v1) uses future target inputs and much larger sample budgets, while [DeepMimic](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf) explicitly identifies fixed phase as a recovery limitation. Our actor has neither target poses nor a teacher clock. Continuing through the fly graph and eventually ending reference losses remain requirements.


Broader-exploration qualification and actual launch/resume/routing checks
passed. The endpoint finished across three CPU segments, ending in
artifacts/repertoire/broad-mocap-20261104/training-resume-2. The engineering probe
measured excitation std.01883→.09278 and raw command clipping.00918→.08825;
that established increased exploration, not learned movement. All 512 updates
stayed within analytic KL .02. These optimizer/process checks did not predict
physical success. See the [RL research review](rl-methods-research-20261104.md)
and [bounded fresh-interface audit](../ops/free-mocap-interface-audit-20261104.md)
for the next diagnostic, whose actual status is recorded in [progress](progress.md).

## Fresh quaternion interface: measured input transmission

The [initialization audit](../artifacts/verification/free-mocap-interface-20261104/report.json)
is complete, using 512 saved training teacher observations and 84 fixed training
reference-reset observations. It made no physical steps or optimizer updates;
every parameter remained unchanged.

| Fresh initializer measurement | Teacher observations | Mocap reset observations |
| --- | ---: | ---: |
| Encoder pre-tanh RMS | 3.21 | 4.76 |
| Fraction with absolute pre-tanh signal above 3 | 29.36% | 49.91% |
| Median tanh derivative | 0.1053 | 0.0100 |

The initializer has zero encoder weights for the six rotation entries, three
root angular-velocity entries and all 15 skill/velocity/rate command entries.
Changing only those entries produces exactly zero action change in this fresh
model. These are learnable columns, so this is **not a finding that the completed
trained endpoint ignores them**. Orientation can also be represented by other
physical features. Other tested feature families produce nonzero changes through
the graph. Synthetic input changes are not coherent physical perturbations or
measurements of corrective authority; wider families also receive larger total
perturbation norms. No diagnostic matrix becomes a controller.

This identifies initialization/representation risks alongside the already
measured reference-dynamics mismatch. A separate [teacher continuation control](../ops/free-teacher-continuation-20261104.md)
tested actual saved muscle excitations in the quaternion body before another
fit. It is complete: **0/8 continuations passed**, with falls at 1.48–1.98 s.
All 1,264 native decisions, including fall tails, remained finite. These are
open-loop teacher-command replays, not graph feedback or learned skills. None
of these continuations is admitted as a two-second physical teaching example.

## Why recorded commands are insufficient here

The [saved-trace audit](../artifacts/verification/free-teacher-continuation-20261104/error-audit-v2/report.json)
confirms exact command alignment and identical muscle activations. Marker error
after the first 20 ms is 7.58–36.48 micrometres; by 0.5 s it is 0.84–7.35 mm,
then it grows into a fall. The [error plot](../artifacts/verification/free-teacher-continuation-20261104/error-audit-v2/error-growth.png)
shows actual zero activation differences on a linear axis. The original plot
is preserved; its log-axis floor must not be mistaken for measured error.

A separate [16-decision original-body control](../artifacts/verification/free-teacher-continuation-20261104/scalar-alignment.json)
reproduces all eight original next states exactly with saved solver warm starts.
Zeroing those warm starts produces at most 2.28e-14 generalized-position and
3.05e-12 generalized-velocity differences after one interval. This verifies the
recorded-command/state alignment and measures this immediate warm-start effect.
It does not establish the cause of late divergence in the quaternion body.

## Closed-loop teacher adapter and native constraint difference, 5 November

The new [actual-sensing adapter](../ops/free-teacher-feedback-20261105.md)
qualifies physical orientation, velocity, acceleration and the released teacher's
mixed-time measurements. It maps the quaternion body's actual acceleration into
the teacher's scalar coordinates; it does not substitute acceleration calculated
by an independent old-body simulation. The student never uses this privileged
observation interface.

The first qualification failed because it required those two native simulations
to have identical accelerations. The [eight-state constraint audit](../artifacts/verification/free-teacher-feedback-20261105/constraint-covariance-audit.json)
found native acceleration differences of .0988–3.4033 in generalized coordinates.
With v_old = T v_free and a_old = T a_free + c, the measured constraint right-hand
side difference matches J_old*c within 6.29e-12. A diagnostic-only reference-
acceleration compensation restores agreement within 1.19e-11; disabling
constraints in both diagnostic copies also restores agreement. Neither change
is deployed. Mass, actuation and bias transformations pass their independent
checks. Earlier kinematic/state-transfer checks did not establish complete native
dynamic equivalence. This instantaneous finding does not prove the sole cause of
late replay falls or establish teacher overfitting.

MuJoCo documents its [constraint objective and reference acceleration](https://mujoco.readthedocs.io/en/latest/computation.html),
and its [integration/cache ordering](https://github.com/google-deepmind/mujoco/blob/main/doc/programming/simulation.rst).
These explain why both coordinate conventions and measurement time matter. The
local evidence uses the pinned MuJoCo 3.17.0 implementation, not an assumed exact
agreement between separate simulations.

The separate [v2 qualification](../artifacts/verification/free-teacher-feedback-v2-20261105/report.json)
passes 16 observation cases, an independent native spatial-acceleration oracle,
actual capture-versus-batched stepping and singular-coordinate refusal. Normalized
observation error is at most 1.372e-12, teacher commands match exactly, and the
native measurement capture leaves integration states exactly unchanged.
Engineering cost: 100 native substeps and 32 teacher calls; no optimizer.

The [matched physical control](../artifacts/verification/free-teacher-closed-loop-20261105/report.json)
then passes **8/8 original-body and 8/8 quaternion-body two-second walks**, versus
0/8 for the previously completed recorded-command playback. It uses 1,600 actual
control decisions and fresh teacher feedback, without live pose writes or root
assistance. The [24-run comparison viewer](../artifacts/verification/free-teacher-closed-loop-20261105/viewer/index.html)
includes every prior replay fall. All clips, camera modes and playback pass
software-browser checks; selected fall/upright frames were inspected. This is
privileged teacher performance, not a learned fly-graph improvement.

A subsequent declared [feedback-distillation method](../ops/feedback-distillation-20261105.md)
collected 16 six-second teacher walks from separate training starts, half with
20–40 N seeded upper-body pulses. **16/16 pass** the height, progress, lateral and
no-fall admission criteria (4,800 physical decisions, zero invalids). The initial
phase-free graph controller passes **0/8** matched six-second excluded-training
calm trials (2,400 decisions, zero invalids). These counts measure the new body and
interface, and must not be substituted for the old retained controller's gates.
The fixed 4,096-update fit is now complete and **rejected**: the student still
fails all eight six-second calm tests. Median first fall changes from 1.09 to
3.01 seconds, with zero numerical invalids. Longer survival is not stable walking.
The correction collection produced 51 admitted teacher takeovers out of 63,
3,825 labels and 6,832 native decisions; all failed branches are preserved. No
retained pin changed, and the conditional mild-pulse screen was not opened.

There is a data-distribution limitation to inspect: each admitted 1.5-second
branch supplies 75 labels, but only its first row is at the exact state reached
by the student. Thus first takeover rows make up only 0.667% of draws from the
half-original/half-branch second-stage mixture. This does not prove the cause
of the falls. The [frozen error audit](../ops/feedback-fit-error-audit-20261105.md)
will separate ordinary walking, first corrections and subsequent teacher steps
before choosing another method. No new learning endpoint has been declared.
The student remains reference/phase/clock free; a later task-only stage must
remove teacher/reference losses entirely. A movement repertoire and sustained
strong-push recovery remain unfinished.

## 5 November 01:58 — correction-error audit complete; fresh weighting hypothesis

The frozen fitting audit COMPLETED in 15.879 s, peak RSS 699,660 KiB, with zero
optimizer updates, native physics or teacher queries. All weights/input hashes
remain exact. Root artifacts/verification/feedback-fit-error-20261105. On the
rejected endpoint, original teacher action/excitation MSE is .006281/.002308;
the 51 first takeover rows are .063879/.023180 (about 10x). The 3,774 later teacher
rows are .011689/.004001. Teacher within-group action difference is exactly zero,
so the 138 shared output groups can represent these labels. No normalized input
clips at +/-10; encoder saturation near 33% does not prove loss of information.
These are training-label diagnostics, not physical improvement or model selection.
Do not repeat the audit or reuse the rejected actor.

Fresh experiment declared in ops/correction-weighted-fit-20261105.md. Exactly
4096 supervised updates from original 7d09…; same graph/architecture/objective,
but second-stage batches contain 64 original / 32 first-takeover / 32 later rows.
This changes first-correction weighting from .667% to 25%, without recollecting
data. New implementation compiles; actual changed-sampler qualification has NOT
run yet. Run scripts.qualify_weighted_feedback before production. Existing native
and base qualifications stay sealed. Production root correction-weighted-fit-
20261105; unchanged six-second physical gates. No new learning is active yet.


## 5 November 02:22 — weighted audit/gallery complete; data-coverage investigation

The weighted endpoint38ffb1a8… is REJECTED and fully reviewed. Its frozen audit
completed with zero optimizer/native/teacher calls. First-takeover action MSE
falls .063879→.004275 (about15-fold); ordinary teacher error rises
.006281→.007578 and later recovery error .011689→.016216. Corresponding excitation
errors: first .023180→.001138, teacher .002308→.002805, later .004001→.005652.
Fitting the51 emphasized states better did not improve walking. This does not
identify the sole cause, establish graph impossibility or justify reusing this
actor. Report: artifacts/verification/weighted-feedback-fit-error-20261105/report.json.

All28 comparison clips passed software-browser playback/camera checks. Parent
inspected weighted seed40 and44 falls (clips16/20); ground and full recorded
falls are visible. Viewer: artifacts/repertoire/correction-weighted-fit-20261105/
viewer/index.html. Pipeline receipt saved in that root. Audit+gallery scope30.697s,
peak829,040KiB under1GiB; no GPU. No job from this pipeline remains active.
README is updated. Both retained pins and unopened final tests remain unchanged.

Next investigation is a separately declared noisy-teacher physical control,
not another fit-weight adjustment: bounded correlated errors in the138 grouped
motor commands, then fresh feedback teacher continuation from visited states.
It uses the released privileged teacher, not a failed graph actor. A DART-inspired
coverage test is not a faithful reproduction of DART's optimized covariance, and
teacher robustness is not learned student recovery. No next learner is declared.

## 5 November 02:43 — noisy-state teaching complete; CUDA qualification queued

The new noisy-teacher control COMPLETED:8/8 four-second sources and64/64 pure
1.5-second continuations pass,6400 native decisions/teacher calls,zero invalids,
zero graph actor/optimizer calls. Exactly4800 qualified pure-continuation rows
are admitted; noisy intended commands are preserved separately and excluded.
Data SHA5a82a75262a821013fe2fe803f5483fba38d881a1c38500e8ce4440cdfdc3a53.
Root artifacts/verification/noisy-teacher-control-20261105; report SHA
0b8a6189b99017e9ad77714e6b51a8c0bb67980d53cde7233e9b70ffe907b405.
Collection62.58s,scope65.848s,peak1,827,280KiB under3GiB. This is privileged
teacher feedback under correlated grouped-command noise, not learned recovery.

Saved-prefix comparison confirms exact initial physical states and actual state
perturbations: maximum root displacement differences.0288–.1663m,root-velocity
RMS differences.0402–.0907m/s,nominal feedback-action RMS differences.1456–.2212.
No new physics was needed for that audit. All10 saved clips pass software-browser
checks; parent inspected clip0. Gallery scope8.038s,peak393,156KiB. Viewer and
pipeline-complete.json are in that diagnostic root. Do not repeat collection.


## 5 November midday — intrinsic fit and longer student-state teaching

The frozen-graph CPU coverage fit completed16,384 updates and passed4/8 six-second
calm trials. Allowing existing neuron gains/biases to learn at the same dose and
sampler produced5/8. Both are below the unchanged6/8 gate and rejected. The latter
endpoint d21fef31… completes seed42, regresses early falls41/44 and delays46's fall.
All2453 intrinsic review decisions are finite, with full falls preserved. Conditional
mild/30s gates stay closed; both retained pins and final tests unchanged.
[Intrinsic44-run comparison](../artifacts/repertoire/intrinsic-graph-fit-20261105/viewer/index.html).

The intrinsic frozen audit finds original/noisy action MSE .00286635/.00286453,
versus frozen graph .00287361/.00286894. Excluded old takeovers remain .02686924.
Near-identical average training error does not explain different physical outcomes;
extra short survival is not recovery. These are measured fitting limits, not proof
of teacher overfitting or inadequate graph capacity.

A distinct data-coverage diagnostic uses the completed student only as a frozen
TRAINING-state provider. Eight4s sources and all32 pure4s teacher branches pass;
8000 finite native decisions,6400 admitted labels,zero missing snapshots. Exact
full-state/observation restoration and all label provenance pass saved-data audit.
First teacher-vs-student raw action RMS ranges .0533–.3409,median.1351. No optimizer
or new development/final states. The existing packet/teacher qualification was reused.
[12-run data gallery](../artifacts/teaching/current-student-coverage-20261105/viewer/index.html).

This is a physically filtered learner-state aggregation hypothesis, not a faithful
DAgger reproduction. It changes both the source-state distribution and continuation
length relative to noisy-teacher data. Its teacher still uses reference timing;
the deployed graph input has no teacher clock/phase/reference. The prepared fresh
fit mixes64 original/32 noisy/32 new rows after2048 original-only updates, at the
same16384 total dose. No result yet; actual sampler/restore and launcher checks
must pass before production. See [the declaration](../ops/student-coverage-fit-20261105.md).


## 5 November13:25 — student-state fit passes calm screen, fails mild pushes

The completed fresh16,384-update endpoint5ec397ec… passes6/8 six-second calm
trials versus the prior intrinsic5/8. Seed46 newly completes;41 falls earlier
(2.08→1.24s);44 delays its fall(2.16→5.70s) and remains failed. The next unchanged
mild-pulse gate gives3/8,below6/8. The endpoint is REJECTED,with no30s admission,
resumption or promotion. All4860 native decisions are finite; no teacher calls.
There is no prior intrinsic mild baseline because its calm gate was closed.
Short survival is not sustained balance or large-impulse recovery.

The fit used64original/32noisy/32calm-student teacher rows after its2048-update
warmup,with learnable neuron gains/biases and fixed wiring. It took48.91 learner
minutes over two CPU segments; final peak897,108KiB. Physical review took44.43s,
peak2,183,940KiB under3GiB. Retained pins/unopened final tests remain unchanged.
A60-run comparison gallery is pending software-browser/visual inspection.

The next separately declared data diagnostic samples actual pushed TRAINING
student states at four offsets after each pulse. The teacher must demonstrate
four-second physical continuations before rows are admitted. This tests available
corrective examples,not a new learner. Read
[the declaration](../ops/disturbed-student-coverage-20261105.md).


## 5 November: recorded forecasts versus native action effects

The short dynamics predictor completed20,000 ensemble iterations (60,000 member
updates) in400.65CPU learner seconds. Held-out200ms heel forecast medians were
6.44/7.68/8.89mm in calm/noisy/pulse-onset recordings, with velocity medians
.030/.032/.039m/s. All prospective offline gates passed. Future executed commands
were explicit predictor inputs, generated by feedback controllers in the source
recordings. Good offline accuracy did not demonstrate intervention accuracy.

The separate native test restored32 held-out TRAINING states and executed four
fixed command sequences each.32 baseline replays matched and4 exact repeats
passed. All1320 decisions were finite, with no falls inside the200ms horizon.
The frozen model's median heel error on32 recorded sequences was
0.70cm; on96 modified sequences it was
19.69cm. The corresponding root-velocity
medians were0.027 and
0.840m/s. Thus the aggregate failure
is specifically associated with new commands in matched states, not a failed
native reset. Its paired action-effect error was2.29× actual effect magnitude;
zero-effect prediction would score1. Improvement correlation was.063, and only
one proposal was predicted to improve the narrow root-velocity objective.
The model is rejected for native action prediction/planning. This does not
uniquely identify the representation/data cause or explain prior actor falls.

[Forecast, action-effect and contact plots](../artifacts/dynamics/short-predictor-20261105/evidence/index.html)
are inspected. Contact loads retain their preceding2ms solver timestamp;
clearance is actual capsule geometry. These short windows establish neither
sustained balance nor a learned recovery step. No contact-prediction head exists.

The next separately declared test uses762 finite native intervention examples
at127 fitting-only states, three amplitudes and paired random directions.
Collection completed7660 decisions in53.25scope seconds, with no teacher/actor/
optimizer calls or falls. All validation seeds24/25/32 remain excluded. Fresh
ensemble initialization, equal32/32 original/intervention batches and fit-only
mixture normalization are qualified; production has not started at this entry.
[Method and unchanged gates](../ops/intervention-predictor-20261105.md).
Existing validation outcomes will be re-predicted without repeated physics.
Even a pass requires unseen intervention confirmation and contact prediction
before planning; all later deployed learned motor commands stay through the graph.


## 5 November evening: intervention coverage and a measured fitting gap

Adding 762 actual command interventions improved the analysis predictor's native
ranking correlation from .063 to .638 and normalized paired-effect error from
2.292 to .420. It still failed heel accuracy and confirmation (41/60, 68.33%).
Adding 28 explicit current foot geometry/velocity/clearance fields did not repair
this: the new fixed endpoint gives .612 ranking and 40/60 confirmation, with
native heel medians 2.80–6.81 cm. Both models remain rejected for planning.

The frozen explicit-foot fit predicts its training interventions at nominal
amplitude .05 to 2.03 mm median heel error (p90 4.47 mm), versus 42.99 mm on the
96 held-out modified proposals (p90 86.82 mm). Recorded training/validation
medians are 2.86/6.34 mm. This motivates more command-direction coverage, rather
than merely lowering label error further. It does not separate every effect of
state, direction and clipping or establish why a motor controller falls.
[Fit-gap plot](../artifacts/dynamics/foot-predictor-20261105/fit-gap/fit-gap.png).
No new simulation or weight update was used for this audit.

The separately declared [direction-coverage test](../ops/direction-predictor-20261105.md)
adds nine new random directions at each of the same 127 fitting starts, preserving
amplitude frequencies and all validation boundaries. Collection is active at
this entry; no new fit/result is claimed. Retained motor pins are unchanged.
All prior predictor reviews/plots and this frozen audit are complete.


## 5 November 21:41: sequence prediction and explicit load supervision

The completed direction-coverage fit improved native heel medians to
2.10/2.11/3.78 cm and ranking to .673, but 43/64 confirmations (67.19%) and
accuracy failed the unchanged gates. Its subsequent causal sequence test uses
the same windows and adds saved intermediate outcomes, with a recurrent model.
That endpoint improves ranking to .709 and normalized effect error to .366;
heel medians are 2.20/1.91/3.98 cm and 39/57 confirmations (68.42%). It remains
rejected. Shorter-horizon accuracy does not replace the 200 ms requirements.
Both completed plots/reviews are preserved; no native validation physics repeated.

The next [load-supervision hypothesis](../ops/load-sequence-predictor-20261105.md)
adds an auxiliary two-foot classifier while preserving the physical loss and
fresh initialization. Actual existing intervention traces provide 60,960 labelled
foot samples. Original recorded teacher/learner traces lack saved solver loads;
they are explicitly masked, not labelled as unloaded. Loading is defined at10%
body weight and timestamped2ms before state, so these events must not be called
first geometric touchdown. Cache preparation is complete; engineering qualification
is pending at this entry, and no performance result is claimed.

[ContactNets](https://proceedings.mlr.press/v155/pfrommer21a.html) motivates explicitly
representing contact-induced discontinuities. Our auxiliary supervised classifier
is a different, smaller hypothesis; it has no complementarity solver, full-body
state forecast or model-based policy update. All future learned motor commands
must still traverse the fly graph. The tested root-velocity objective is narrow:
passing it cannot establish COM/momentum regulation, sustained balance or recovery.
An admitted predictor would still need unseen action/contact confirmation before
any separately declared planning or graph-learning use.


## 5 November 22:18 — load supervision and state coverage

The load-supervised endpoint completed all20,000 ensemble iterations and remains
rejected: native heel medians2.25/1.81/4.32cm (calm/noise/pulse), load-onset F1.656.
Ranking.765 and33/42 confirmed improvements78.57% pass their individual gates.
No model-control or recovery admission follows. Original reviewer NameError was
preserved and repaired in a separate entrypoint; original source/bytes remain,
and repeated offline outputs were byte-identical. No new validation physics.
All six plots are inspected in the [review gallery](../artifacts/dynamics/load-sequence-predictor-20261105/evidence/index.html).

The frozen10317-row audit finds fitting load-onset F1.91595, loaded/unloaded
state F1.9914/.9842. For .05-amplitude interventions heel median is8.445mm fitting
versus30.824mm held out. This supports the predeclared broader-state experiment;
it does not establish the sole cause or guarantee improvement. Missed observed
loading events include27/60 single-sample,8/15 longer and34/76 right-censored
events. The issue is not limited to brief contacts. Thresholds and censoring remain
unchanged. Both [fitting-gap](../artifacts/dynamics/load-sequence-predictor-20261105/fit-gap/fit-gap.png)
and [load-gap](../artifacts/dynamics/load-sequence-predictor-20261105/fit-gap/load-gap.png)
plots are inspected. No optimization or physical stepping occurred in the audit.

The new [state-coverage declaration](../ops/state-sequence-predictor-20261105.md)
adds256 new starts from the same32 fitting episodes, excluding validation seeds
and previously collected indices. All1536 proposals/15360 decisions completed
with zero falls or numerical failures; full commands, forces and states saved.
The expanded cache passes all200ms endpoint and2ms solver timestamp checks.
Qualification of the fresh same-architecture20k fit is pending at this entry.
Physical-state diversity and fresh command directions change together. This is
analysis data, not new graph skills, and all old physical/load gates remain.


## 5 November 22:54 — broader states improved physical forecasts, not load timing

The complete20k broader-state endpoint remains rejected. Calm/noise median heel
errors fall from2.25/1.81cm to1.58/1.33cm, now passing; post-pulse median improves
4.32→3.34cm but p90 worsens6.93→8.10cm. Rank correlation .765→.810;
31/40 confirmations77.5% pass, but load-onset F1 .656→.645 fails. More fitting
states and fresh directions helped some motion predictions without solving
load timing. This is not an ablation proving which addition caused the changes.
All saved native/recorded reviews completed without new physics; all six
[plots](../artifacts/dynamics/state-sequence-predictor-20261105/evidence/index.html)
are inspected. Motor controllers and unopened final tests remain unchanged.

The next [initial-support audit](../ops/initial-support-audit-20261105.md) checks
whether an analytic current-state contact solve provides stable information
beyond overlap geometry. This is not a real sensor or a learned controller.
MuJoCo's [forward-dynamics API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward)
can evaluate forces without advancing time. Installed3.17 headers explicitly
include qacc_warmstart in mjSTATE_INTEGRATION; the audit compares inherited and
fresh zero warm starts and float32 input effects. It does not assume different
warm starts are identical or use solver fragility as a controller excuse.
Exactly256 fitting starts, no held-out starts or time integration; original
200ms forecasting/loading gates remain unchanged. Result pending at this entry.

## Initial-support audit, 5 November 23:12

The 792 forward-only calculations passed numerical checks, but the proposed
feature did not beat geometry for the first18ms load label: balanced accuracy
.9116 versus.9237. No support-feature fit is admitted by that result. No physical
integration, learning or new controller was involved. The next saved-label audit
examines whether transition frames concentrate classification errors; see
[the declaration](../ops/transition-load-audit-20261105.md).

## Transition concentration, 5 November 23:19

The saved-data audit supports a narrowly scoped loss experiment: loading and
unloading transitions comprise6,338/82,512 eligible fitting pairs (7.68%). The
completed predictor's state error on transition frames is35.77%, compared with
4.60% elsewhere. This is an association, not proof of a causal training defect.
The fresh experiment changes only auxiliary transition weighting from1 to4,
with valid-weight normalization and unchanged physical loss and evaluation gates.
Qualification is queued with a bounded automatic review; no motor update or
planning admission. See [declaration](../ops/transition-sequence-predictor-20261105.md)
and [progress](progress.md) for actual status.

## Completed dynamics comparison, 5 November 23:34

These are fixed-endpoint analysis predictors, all **rejected**. They were scored
against the same saved 128 native outcomes; this table adds no inference or
physics. The models do not drive the body. Lower errors here have not yet
produced a new walking or recovery controller.

| Change from preceding method | Heel median, calm / noise / pulse (cm) | Pulse heel p90 (cm) | Action ranking | Confirmed predicted improvements | Load-onset F1 |
| --- | --- | --- | --- | --- | --- |
| [Initial action-intervention data](../artifacts/dynamics/intervention-predictor-20261105/native-review/report.json) | 3.43 / 3.15 / 6.68 | 9.52 | 0.638 | 41/60 (68.3%) | Not predicted |
| [Explicit current foot fields](../artifacts/dynamics/foot-predictor-20261105/native-review/report.json) | 3.12 / 2.80 / 6.81 | 9.72 | 0.612 | 40/60 (66.7%) | Not predicted |
| [More fitting action directions](../artifacts/dynamics/direction-predictor-20261105/native-review/report.json) | 2.10 / 2.11 / 3.78 | 8.56 | 0.673 | 43/64 (67.2%) | Not predicted |
| [Causal sequence forecasts](../artifacts/dynamics/sequence-predictor-20261105/native-review/report.json) | 2.20 / 1.91 / 3.98 | 6.07 | 0.709 | 39/57 (68.4%) | Not predicted |
| [Auxiliary foot-load labels](../artifacts/dynamics/load-sequence-predictor-20261105/native-review/report.json) | 2.25 / 1.81 / 4.32 | 6.93 | 0.765 | 33/42 (78.6%) | 0.656 |
| [Broader fitting-state coverage](../artifacts/dynamics/state-sequence-predictor-20261105/native-review/report.json) | 1.58 / 1.33 / 3.34 | 8.10 | 0.810 | 31/40 (77.5%) | 0.645 |
| [Transition-weighted auxiliary loss](../artifacts/dynamics/transition-sequence-predictor-20261105/native-review/report.json) | 1.78 / 1.71 / 3.26 | 7.89 | 0.748 | 28/34 (82.4%) | 0.717 |

Broader state coverage improves median foot accuracy and action ranking, while
pulse tails and loading-event timing still fail. The 16 pulse proposals come
from four starts with four branches each; they are not 16 independent episodes.
The predicted-improvement denominator changes with the predictor's choices.
The scored objective is root-velocity error after 200 ms, not whole-body COM,
angular momentum or sustained recovery. These already opened development cases
cannot serve as the required future unseen confirmation.

The transition-weighted endpoint was added on6 November00:26 after all20k
iterations and six inspected plots. It matches more loading onsets (80→99), with
more spurious ones (17→26); F1.717 and post-pulse heel error still fail. It is
rejected, with no planning or motor admission. The next
[fitting-only velocity-residual audit](../ops/velocity-residual-audit-20261106.md)
tests target variance before any separately declared fresh learner. No
intermediate selection or acceptance-threshold change follows this comparison.

## Velocity-residual audit, 6 November 00:37

The fitting-only audit passed its predeclared criterion: pooled centered target
variance ratio .5255, original/intervention .4684/.5956, with exact reconstruction.
The200ms ratio is .8711; the advantage is strongest earlier and some lateral/
vertical components worsen. No validation predictions or physics were repeated.
Its plot is inspected. A fresh [residual experiment](../ops/residual-sequence-predictor-20261106.md)
keeps original normalization/loss scales and adds current-velocity motion at the
prediction output, leaving the network to predict corrections. Qualification is
queued; this is not a learned improvement or planning admission. All200ms gates,
including load timing, remain unchanged. See progress for actual results.
