# Physical teacher continuation in the quaternion body

The broad 262k endpoint and its 32-run gallery are complete and rejected. The
fresh-interface audit is complete; it does not establish physical authority or
explain the trained endpoint. Before another fit, establish a physical walking
control for the new body using existing, licensed teacher recordings.

This is a new short open-loop continuation diagnostic, not a repeated coordinate
conversion qualification or a new learned graph controller. Reuse the qualified
conversion and original training recordings. Load only training seeds 10–13,
starting at recorded control indices 100 and 200 (eight fixed cases). Verify the
sealed source hashes and absence of external forces. Transfer the complete
physical pose, velocity and activation once; the previously qualified conversion
sets coordinate-dependent solver warm starts to zero. Replay the recorded actual
700 muscle excitations in the unchanged quaternion body at the original 20 ms
interval. Do not regenerate teacher actions, load a rejected actor, write poses
during stepping or supply external/root assistance.

Record two seconds per case. If a fall occurs, retain another 1.5 seconds with
the available recorded controls, bounded by 3.5 seconds/175 decisions per case.
Total at most 1,400 native decisions, no optimizer or graph-actor calls. Refresh
current-state kinematics/contact measurements before judging outcomes. Preserve
invalid states/warnings and stop that case without inventing a valid transition.

Compare each native continuation with the corresponding saved source states
using current recomputed Cartesian pelvis positions, not stale recorded derived
positions. A case passes only with finite physics, no fall through two seconds,
minimum pelvis height at least .65 m, at least .8 m source horizontal progress,
at least 80% of that progress in its direction, and horizontal trajectory RMS
error at most .15 m. At least six of eight cases must pass to admit these as
candidate physical walking examples for a later declared teaching/reset method.
Save every case and its actual controls/integration states. This does not admit
raw mocap starts, teach jab/dance/sport, establish feedback or qualify recovery.
An open-loop replay must not be described as a new graph performance.

CPU only under AIRA, 1 GiB, 180-second runtime/200-second outer/220-second AIRA
bounds. Respect the GPU hold through 5 November 01:00 Tallinn. No sub-agents,
final-test use, checkpoint promotion or changes to existing qualified sources.
Artifacts: `artifacts/verification/free-teacher-continuation-20261104`.

The initial 1280 MiB request was cancelled while still queued, with exit 143,
no owned scope/queue remaining and no diagnostic output/physics. It was reissued
at 1 GiB using comparable native audit peaks below 0.7 GiB. The case definitions,
code, duration and gates are unchanged. Reservation receipt:
`artifacts/runtime/free-teacher-reservation-20261104.json`.

After the eight-case result, inspect saved marker/activation divergence without
new physics. A separate alignment control replays exactly one 20 ms interval in
the original scalar body from each of the same eight saved starts, with its
saved solver warm start and with a zero warm start (16 decisions total). Compare
qpos/qvel/activation with the original next state. Reuse the completed quaternion
first-step traces; do not rerun its eight trajectories. This can isolate command
alignment and the size of warm-start effects, not prove a cause of late falls.
No optimizer, teacher inference or new action labels. CPU 768 MiB/90-second AIRA
bound for this short control. Preserve all prior outcomes and gates unchanged.

## Completed results, 4 November 23:27 Tallinn

The eight quaternion continuations completed 1,264 native decisions, including
full fall tails, with zero numerical invalids. None passes: all fall at
1.48–1.98 s. No examples admitted and no graph-learning or feedback claim.
The scope exited normally in 11.06 s, but AIRA reported peak RSS at its 1 GiB
cap. This is not adequate demonstrated headroom. Future comparable diagnostics
should avoid unnecessary learning-library imports or reserve more memory.

Saved commands and activations match exactly. The saved-trace error audit and
inspected corrected plot are in `error-audit-v2/`; the original `error-audit/`
is preserved. Plot correction ran no physics or optimization. Initial marker
errors of 7.58–36.48 micrometres grow substantially under open-loop playback.

The sixteen original-body alignment decisions completed normally in 1.27 s,
peak RSS 562,408 KiB. All eight saved-warm-start intervals reproduce qpos/qvel/act
exactly. Zero-warm-start errors are at most 2.28e-14 qpos / 3.05e-12 qvel, with
activation still exact. See `scalar-alignment.json`. This isolates command
alignment and immediate warm-start magnitude, not the cause of the later falls.

Do not repeat these controls or turn their failed trajectories into accepted
teaching data. Next investigate a qualified closed-loop teacher observation
adapter, including coordinate acceleration and measurement timing, before
declaring a fresh physical continuation. There is no such teacher result yet.
