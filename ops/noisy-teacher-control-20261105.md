# Correlated motor-error teacher control — declared 5 November, 02:23

Both graph fits are complete and rejected. Weighting 51 first-correction states
reduced their action error about fifteen-fold but increased ordinary/later-step
errors and reduced walking survival. Do not resume either actor. This test asks
whether small ongoing motor-command errors expose a wider set of states from
which the existing feedback teacher can physically continue walking.

DART perturbs the supervisor while collecting demonstrations to expose recovery
states, and optimizes the noise distribution to approximate learner error. This
pilot uses fixed, bounded correlated noise; it does not implement that covariance
optimization or reproduce DART's published gains. [Primary paper](https://goldberg.berkeley.edu/pubs/DART-CoRL17-cam-ready.pdf).
DAgger instead obtains expert labels on learner-induced states. Our completed
single-round takeover collection was much smaller than a repeated aggregation
method. [Primary paper](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf).

## Fixed physical scope

- Reuse the qualified actual-sensing `TeacherWorld`, quaternion body, complete
  reset/cache packet handling and recorder. Do not repeat their qualifications.
- Eight already-used calm teacher starts: seeds 20,22,24,26,28,30,32,34, index100.
  Four seconds each, with full conditional fall tails. Existing successful calm
  bank prefixes provide context; do not rerun unperturbed controls.
- No external shove in this isolating test. At every20ms control decision add
  an independent innovation for each of the138 existing muscle groups to the
  teacher's raw command. Noise recursion: eta=.8*eta + .04*sqrt(1-.8^2)*Normal(0,1),
  clipped to[-.12,.12]; eta starts at zero for each seed. Generator seed54000+seed.
  Expand identically within muscle groups, then clip executed raw actions to[-1,1].
  Record nominal teacher action, noise, actual action/excitation and clipping.
  The .04 value is a fixed small-error probe, not an optimized or measured optimum.
- Save full native states at .4,.8,1.2,1.6,2.0,2.4,2.8,3.2 seconds while not fallen.
  From each of at most64 snapshots, run the unmodified feedback teacher for1.5s,
  with full conditional fall tails. Require the existing branch criteria:
  no fall/invalidity, pelvis>=.65m, >=.9m forward progress, lateral<=.5m.
- At most12000 production decisions including all noisy and branch fall tails.
  Native numerical failure aborts collection and preserves evidence; do not weaken
  guards. A scalar teacher chart refusal is recorded and disqualifies that trial.
  Post-fall chart refusal may hold the last command only for the explicit fall tail,
  as in the existing recorder. Never label such held rows as teacher targets.

## Checks, data and decision

Before native collection, deterministic generator/reset, group equality, bounds
and zero-noise identity checks must pass. During actual recording verify executed
excitation against the sigmoid transform of the saved noisy raw command. Reuse
the completed packet/reset qualification; do not recollect engineering examples.

Record every trial and branch, failures included. Admission for this data pilot
requires at least6/8 noisy four-second trials, at least32 successful continuations
distributed over at least6 starts, and zero numerical invalids. These are teaching
data criteria, not student performance. Only unperturbed successful branch rows
enter `admitted.npz`. Nominal intentions during noisy execution are saved separately
for diagnosis and explicitly excluded from that admitted archive: their exact
commands were not the executed commands. No actor, optimizer or final-test seed.

Output: `artifacts/verification/noisy-teacher-control-20261105`. Code:
`scripts.collect_noisy_teacher`. All controller pins stay unchanged. Inspect
force/action records and selected successful/failed replays before any new fit.
If this passes, a separately declared fresh learning method may use the admitted
bank; no automatic learner is authorized by a data-admission flag. Later task-only
training must remove reference losses; the deployed actor stays graph-dependent
and clock/phase/reference free. The training teacher remains privileged.

CPU only, one thread, AIRA3GiB reserve/cap because the last teacher-loaded review
reached its2GiB cap. Runtime/outer/AIRA limits600/630/660 seconds with --overnight.
Estimated2–5 minutes plus queue time, based on earlier teacher branch collection;
measure actual cost. Do not overlap another owned compute job. Check both AIRA
sections, current time and pause markers first. No GPU or paid compute.
