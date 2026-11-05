# Repeated disturbances and recovery steps

Requested on **30 October 2026**: sequences of jabs, pushes and shoves with random
spacing, directions and strengths, including very strong shoves that challenge
the controller to take a fast step outside its usual gait rhythm and use torso
and arms to recover. This is a learning objective, not an achieved behavior.

## Implemented schedule

The **1 November** [biomechanics objective design](biomechanics-recovery.md) adds
momentum-aware braking, feasible future support and coordinated shoulder/arm
motion. It permits transient angular momentum and multiple recovery steps.
The diagnostic foundation is implemented; its proposed rewards are not trained.
Preserve per-pulse censoring and verified load-bearing contact timing when testing
these objectives, and resolve the recorded telemetry alignment issue first.

`Disturbances` accepts either the existing single `push`/`push_choices`, an explicit
chronological `pushes` list, or a seeded `push_sequence` specification. These modes
are mutually exclusive. Sequences are sampled once at reset, independently of
wind and controller state, and the complete realized schedule is saved in metrics.
Thus a teacher, fly controller and feedback intervention can receive identical
forces from the same start. Changing the controller does not change the schedule.

Times are sampled on the 20 ms control grid. Gaps are measured from the preceding
pulse's **end** to the next pulse's start. Pulses do not overlap; at least one
control interval separates them. Each pulse chooses a horizontal world direction,
an anatomical application point, duration and force magnitude. A body-attached
point moves with the body; the force vector stays fixed in world coordinates
during that pulse. These are external forces with real torque about the body COM.

The initial [diagnostic configuration](../configs/fullbody-sequence-diagnostics.json)
contains:

| Tier | Scheduled pulses | Magnitudes and durations | Rest between pulses |
| --- | ---: | --- | --- |
| Gentle | 6 | Jabs 10–25 N for 0.06–0.10 s; pushes 4–10 N for 0.20–0.40 s; shoves 4–10 N for 0.50–0.70 s | 1–3 s |
| Varied | 6 | Jabs 30–80 N for 0.06–0.14 s; pushes 10–30 N for 0.20–0.40 s; shoves 30–70 N for 0.40–0.70 s | 1–3 s |
| Strong | 3 | 80–140 N for 0.20–0.40 s | 2–4 s |
| Very strong | 3 | 150–250 N for 0.20–0.40 s | 2–4 s |

Starts vary from 0.8–1.6 s. Application points include both proximal upper arms,
upper back and chest. Strength should be interpreted using **impulse as well as
peak force**: the very strong tier spans 30–100 N·s. These are exploratory test
loads, not promises that the released teacher or current fly policy can survive.
Trials stop at a physical fall plus the existing 1.5 s aftermath, or the explicit
numerical-failure guard. Remaining sequence forces are cancelled after the first
fall; the saved schedule still records what was planned. A short failed run must
not be described as having received all its scheduled pushes.

The [initial training configuration](../configs/fullbody-sequence-training.json)
uses four gentle pulses plus wind capped at 3 N. Read
[retained-controller.json](../configs/retained-controller.json) for the selected
initializer (300k after the 31 October development improvement). Set PPO's `--horizon` to at least **14 seconds** with this
configuration: the latest fourth pulse can finish at 11.9 s, so the old 6 s default
would silently truncate the sequence. Use `--disturbances
configs/fullbody-sequence-training.json`; preserve the complete realized schedule
and count pulses actually applied before each terminal. Increase difficulty only after matched calm and weaker
sequence evaluations show acceptable behavior; retain the stronger tiers as
diagnostics. Do not replace the original single-push benchmarks or select models
using the opened legacy final-test seeds.

## What to measure

Two force channels remain: wind and the currently active pulse. Sequence traces
add **per-step body IDs**, because the push location can change between pulses.
The native validator checks force timing, vector impulses and body wrenches against
the restored integration state. Replays and the 3D viewer show each pulse's
location/direction, numbered timing markers and force magnitude.

Recovery is evaluated separately between each pulse and the next. A later shove
must not provide the apparent recovery from the preceding one. Labels distinguish
maintained stability, regained stability, an interval censored by the next pulse,
an unobserved/cancelled pulse, and a fall or invalid dynamics. The overall sequence
fails if it eventually falls, even when earlier per-pulse recovery was observed.

Full-body telemetry now records each foot's ground normal force and position.
`scripts.analyze_push_sequence` detects touchdowns only after at least **60 ms
airborne**, followed by **40 ms contact above 2 N**, using 20 ms samples. It compares
first subsequent touchdowns with matched calm runs and saves exact times and
placements. An earlier touchdown is a candidate for inspection, **not automatic
proof of an extra recovery step**: inspect the reference phase, foot placement,
upper-body angular momentum, uprightness and velocity recovery together. Falls
are not relabelled as recovery just because the feet moved quickly.

The 31 October analysis additionally matches same-foot touchdowns monotonically
over the entire valid calm trace, with a 0.2 s matching window and no event reuse.
This avoids pairing different gait cycles when a calm touchdown is just before
a push and its disturbed counterpart is just after it. The older first-after-push
comparison remains explicitly available, but can have this phase ambiguity.
Unmatched events are inspection candidates, not automatically extra recovery
steps; events beyond the calm run's fall/end are marked reference-censored.

The 1 November offline review additionally qualifies contacts using at least
15 mm peak collision-geometry clearance during flight and 10% body-weight normal
load sustained for 80 ms. `scripts.inspect_recovery_steps` restores geometry from
saved states and uses recorded forces, retaining the original contact metric.
These explicit thresholds are inspection aids, not a general definition of a
recovery step. The earlier seed-111 140 ms contact advance fails both qualifiers;
the subsequent load-bearing landing is 20 ms later than calm. See the measured
details and plots in `docs/progress.md` before describing that contact as recovery.

## Tonight's continuation

Use the CPU preparation results in `docs/progress.md` before launching training.
`scripts.prepare_multi_push` records matched teacher/fly development starts,
checks that the calm trajectory is unchanged, validates native forces, calculates
per-pulse/footfall diagnostics and exports selected runs. It does not train a new
controller. Preserve its artifacts rather than rerunning setup each night.

For learning, use soft imitation and the existing physical/task reward, keep torso
and arms trainable, and protect the initializer's useful calm behavior. Evaluate
multiple random schedules and phases, not only attractive selected clips. Select
some complete successful sequences, informative near-recoveries and strong-shove
falls for the viewer; disclose when no successes exist. The strongest shoves are
allowed to break the controller while the curriculum is still being developed.
