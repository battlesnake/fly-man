# Common student physical review — declared before endpoint physics

This is development comparison, not a new promotion gate or final test. Reuse
the completed native body/interface and CUDA-to-CPU actor qualification. Do not
change active training sources, datasets, endpoints or retained motor pins.

All 18 completed endpoints face the same 500 cases: 100 each of calm, wind,
lateral jab, sustained back shove and repeated mixed pushes. Each source archive
40–49 supplies ten distinct start indices sampled without replacement from
50–300, RNG seed 61106200. These archives are excluded from common fitting.
Starts are paired across conditions and models; they are ten source families,
not 100 independent trajectories. Each case runs for 30 seconds unless it falls
or becomes invalid. Falls get 1.5 seconds of continued muscle-driven recording,
with external disturbances cancelled. Numerical invalids stop immediately and
save the attempted action, pre/post state and warnings. A fall-tail invalid is
reported even if an earlier physical fall already ended task survival.

Force schedules are fixed by RNG seed 61106300 + 1000*condition_index + case_id,
at the native 20 ms control interval. Forces have no vertical component:

- Wind: thorax, 0.5–28 s, OU rho .98, stationary per-axis scale 5 N, clipped
  to ±15 N per horizontal axis.
- Lateral jab: one ±Y pulse, 20–140 N, 0.10–0.20 s, start 2–3 s, at a shoulder
  or thorax. Even/odd case IDs balance left/right signs.
- Back shove: +X thorax force, 30–90 N, 0.60–1.20 s, start 2–3 s.
- Mixed: five pulses with random horizontal direction, 30–180 N and
  0.10–0.80 s duration, alternating shoulder/thorax draws. First starts 2–3 s;
  subsequent starts follow the previous pulse's end by 2–4 s. No overlap.

These include loads beyond the teaching-bank distribution. They do not guarantee
an extra step or recovery. Record both scheduled and actually applied impulses;
late pulses may never be reached. Actor receives physical state and the same
walk-forward command only. No teacher calls, clock, phase, online reference,
force cue, pose writes, root assistance or scripted recovery. GRU state starts
at zero for each case and persists within that case, including the fall tail.

Primary descriptive outcomes: physical fall and numerical/actor invalid counts,
failure-free survival curves and restricted mean time through 30 s, forward
progress, lateral drift and COM velocity error from desired [1,0,0] m/s. Record
current COM, linear/angular momentum, torso orientation, actual toe/heel capsule
clearance, foot positions, applied forces/actions and solver foot loads. Loads
are timestamped 2 ms before the associated current state, not relabelled as
current contacts. Report physical and solver timestamps separately. Save qpos,
markers, initial/final native states and complete falls for replay. Long survival
alone is not a claim of restored balance or useful task progress.

Use 2,000 source-cluster bootstrap resamples (seed 61106400) for RMST, terminal
survival, progress and paired model differences. Report all three training seeds
separately before any pooled summary. Wilson intervals may accompany raw counts
but must be labelled unclustered/descriptive. Treat numerical invalids as adverse
failure-free events, not ordinary right-censoring; also show them separately.
Only a normal horizon is censored. Incomplete jobs remain incomplete, never
silently treated as successes or model failures. Completed episode shards can
be verified/skipped when a bounded evaluation continues.

Before endpoint physics, seal the exact case matrix and source hashes, test
schedule boundaries/pairing/statistics and exercise the recorder with discarded
snapshots from the completed CUDA qualification on fitting sources only. Include no-teacher/force/state parity,
GRU reset, fault and fall-tail handling. Engineering weights cannot seed training.
One CPU worker initially, up to 3 GiB, one Torch/BLAS thread, bounded AIRA jobs.
Use measured throughput/memory before adding workers. No CUDA needed for review.
The matrix and recorder are currently implemented/qualified only as evidenced
by their actual reports; this declaration itself claims no completed trial.
