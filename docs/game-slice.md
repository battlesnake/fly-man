# One-room vertical slice

**8 November implementation:** the first manual kinematic prototype now exists at
[web/game/index.html](../web/game/index.html), with [build/use instructions](../web/game/README.md).
It has shared render/collision geometry, a solid glass door/window, open exit,
keyboard movement, mouse swatter, labeled placeholder full fall, RGB64 view,
seeded noise, pause/step/scrub, command replay and JSON export. Four deterministic
tests passed, including 20 fixed fixture exits; these are not learned navigation
results. Software-browser checks passed, but first visual inspection rejected
the audience wall occlusion. A corrected cutaway view passed six software-browser checks on 8 November at
10:50; wide/glass/full-fall images were inspected. Earlier startup failures remain
preserved. [Visual receipt](../artifacts/verification/room-renderer-settings-20261108/pipeline-complete.json).
No muscle control, learned vision, 10 Hz perception policy or complete latency
acceptance is claimed. The original plan below remains the acceptance target.

**Goal:** one watchable character tries to reach an exit, sometimes mistakes glass
for open space, and flees a nearby swatter. This exposes perception, control-rate,
camera and interaction risks while muscle-control research continues. It is a
separate integration prototype; labels must identify its actual motor controller.

**Scene:** one rectangular room, one open patio door, one closed glass door,
one window and a user-controlled swatter. Audience rendering is realistic enough
to distinguish them. Policy view is 64×64 colour, averaged/blurred with mild noise,
faint horizontal wall stripes and deliberately similar distant cue colours.
Glass remains physically solid even when the low-resolution image is ambiguous.

**Control contract:** perception produces desired heading, speed and threat level
at 10 Hz; a motor interface accepts those commands at 50 Hz and returns physical pose,
velocity, contacts and failures. The current teacher is not yet a general steering
controller. First connect the scene and cameras to an explicitly labelled
kinematic stand-in, then substitute a qualified command-conditioned physical
walker. Neither stand-in motion nor a conventional low-level walker is counted as
fly-graph muscle control. A fly graph that only steers a separate walker is shown
as a hierarchical demo, distinct from the main research objective.

**Interaction/review:** fixed wide, chase and orbit cameras; side-by-side policy
view; pause, single-step and replay; mouse swatter movement; seeded episode reset.
Record inputs, commands, applied forces, contacts and controller identity. A hit
triggers a simple labelled placeholder response; learned gestures come later.
Keep complete falls and allow instant reset so failure is visible and entertaining.

**Acceptance:** (1) doors/windows match collision geometry; (2) camera/noise inputs
are reproducible for a seed; (3) no hidden semantic labels reach the visual policy;
(4) input-to-command and command-to-render latency are measured at p50/p95;
(5) switching controller cannot silently replace physics with replay; (6) 20 fixed
room seeds report exits, glass collisions, swatter contacts and timeouts. A room
success does not qualify robust push recovery. The first prototype uses scripted
perception/commands only as an integration fixture, clearly labelled.

**Order/cost estimates:** reuse existing room-calibration and Three.js viewer,
1–2 engineering days for the input/control/replay loop; then 1–3 days to integrate
a usable command-conditioned walker if one exists. Learned visual navigation is
a later separate experiment, not included in that estimate. One-character CPU
physics and light browser rendering first; measure actual latency before choosing
GPU rendering. Existing daytime/night VRAM and pacing limits remain in force.
