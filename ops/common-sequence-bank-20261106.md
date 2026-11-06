# Common sequence bank for architecture/data comparisons

The serial/thread/process comparison is complete. Use four persistent spawned
CPU workers (one Torch/BLAS thread each); measured short-loop 227.31 decisions/s,
5.82 GiB scope peak. No old benchmark or predictor is repeated. All production
muscle commands in the main research track remain through the fly graph.

## Fixed collection

Target 1.6M admitted, genuinely executed decisions. Up to 8,000 seeded five-second
episodes, 250 decisions each, plus at most 75 post-fall decisions per episode.
Maximum 2.6M decisions including tails. Four equal strata: calm; horizontal wind
(OU rho .98, per-axis sigma 5 N, clamp 15 N, .5–4 s); one 20–40 N horizontal jab;
two 15–35 N horizontal jabs. Jab durations .10–.20 s, seeded varied horizontal
directions and shoulder/upper-back body sites. Single onset 1–2.5 s; double onsets
.5–1.2 and 2–2.7 s. Forces end after a fall; every applied force/time/body is saved.
These are measured-teacher-scale disturbances, not strong-recovery success claims.

Episode IDs deterministically select source seed 10–39 and source frame 50–300.
These source IDs index existing training archives, not independent new humans.
Exclude opened actor-development 40–49 and all old validation/final sources.
The repeated source families must remain clusters in later statistical analysis.
Teacher command remains forward 1 m/s; no claim of training turns, speed variation
or the requested mocap repertoire from this bank. This first bank is expert-state
coverage; later DAgger rounds still require the current learners' visited states.

Save contiguous raw current physical inputs (2289 fields) plus 15 commands,
138 exact teacher/executed group actions and actual excitation controls, source/reset provenance, force pulses,
qpos/markers/full falls and actual solver foot loads. Foot loads are the final
pre-integration solver sample, explicitly 2 ms earlier than the current state.
No teacher reference, phase, timestamp or load schedule enters actor inputs.
Teacher metadata needed for replay is separate. New normalization will be fitted
only to this campaign's admitted training rows; all comparison arms use it.

Admit an entire episode only with no physical fall, numerical/chart failure or
held action, all 250 decisions, minimum pelvis .65 m, at least 3.5 m forward and
at most .75 m lateral drift. Failed episodes/tails are retained with zero fit mask.
These criteria select useful teacher labels, not a learned motor controller.
No row is labelled successful merely because the teacher supplied an action.
Do not multiply a teacher's failing recovery targets. Stop new episodes on any
numerical invalid; preserve its native pre/post states and all already completed
episodes. Actor fits/evaluations remain separate, with larger paired physical
comparisons and unchanged historical decisions/pins/final-test separation.

## Pilot and expansion

First execute IDs 0–127 (32 per stratum), at most 41,600 physical decisions with
tails. Reuse these episodes in the final bank; do not recollect. Require at least
24/32 admitted in EACH stratum and zero numerical/chart failures before expansion.
Also audit saved group reconstruction, input dimensions/finite values, force
integrals/timestamps, fit masks, provenance and source exclusion. Physics and
saved-data checks are batched; no repeated launch/resume ceremony per variant.
A failed pilot blocks this fixed collection's expansion; report every stratum
and change its hypothesis explicitly before another method.

Streaming per-episode shards are written by workers. The parent records summary
metrics; complete hashed shards may be reused across ordinary segment deadlines.
An unfinished/failed shard refuses automatic resume and requires an explicit
interruption audit; never silently recollect or erase its cost. Resume permits
only identical campaign sources/method. Stop starting episodes 25 s before the
soft deadline. Initial unit tests cover deterministic splits, impulse boundary/
integral semantics and wind bounds. Existing native teacher/reset qualifications
are reused; each saved group command must reconstruct the executed 700-vector
exactly. No optimizer or new graph actor is part of collection.

Root artifacts/teaching/common-sequences-20261106. Pilot one bounded CPU AIRA job:
8 GiB, learner 840 / runtime 900 / outer 930 / AIRA 960 seconds; no CUDA. Later
segments may use 1500 / 1560 / 1590 / 1620 seconds, ending before overnight wind-down.
Use source/manifest hashes once per campaign entry and per-shard hashes; preserve
failed evidence. Persistent collection rate and storage must be measured, not
assumed from the short benchmark. Estimated raw inputs/actions/controls alone ~17.4 GB for
1.6M rows; diagnostics/compression add cost. Repository disk has 261 GiB free at
declaration. All transient work uses task scratch under /home/mark/tmp.

CUDA student fitting is a separate next step: unpaced --gpu overnight, aggregate
<8 GB, verified allocator/telemetry/restore path. Daytime retains 5/10 ms pacing.
No sub-agents, paid compute, other GPU, queue stealing or unrelated-job changes.
