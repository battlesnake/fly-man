# Observing progress, inspecting failures, and interactive demos

## Purpose

The [biomechanics audit](biomechanics-recovery.md) provides static matched
momentum and arm/leg/trunk contribution plots from saved states. The 2 November
viewers now include aligned momentum and regional-contribution charts plus the
COM/contact-support map; their actual browser checks are recorded in
[progress](progress.md). Hand-reach and additional landing/target overlays remain
future work. Fresh kinematic diagnostics differ from legacy telemetry; preserve
historical readouts and version corrected measurements rather than silently
changing existing videos or scores.

The user should be able to watch selected runs throughout development, understand
where progress has stalled, and eventually interact with the character. Build
observation and recording alongside the first motor experiments, then improve
presentation as the behaviour improves.

This design began on **2026-10-25**. On **2026-10-29**, the first recording pipeline
and [local review page](../artifacts/review/index.html) were implemented: videos,
frame stepping, slow playback, tracking-error plots, and exact observations/actions/
simulator-state downloads. State-based alternate-camera replay is verified for
recorded body state, with a camera selector and fixed same-seed comparisons.
A [canvas skeleton inspector](../artifacts/inspector-walking-candidate/index.html)
adds camera rotation/zoom, timeline scrubbing, single-step playback, and a
reference-target overlay; browser control checks pass.
A [Three.js run viewer](../artifacts/three-viewer/index.html) now adds the detailed
bone meshes and muscle paths, run selection, fixed wide/chase/orbit cameras,
reference overlay, force markers and tracking-limit event buttons. It contains
the requested long failures and successful sideways-push runs. See the
[viewer guide](run-viewer.md) for controls, export precision and reproduction.
A separate [room sensor viewer](../artifacts/vision/room-calibration/index.html)
compares matched scene passes, near/far cues and noise settings. Connecting room
vision to the human, substep impact recording, and live policy interaction remain
future work.
See [progress](progress.md) for measured results.

The 1 November [frozen-noise review](../artifacts/exploration-review-20261101/index.html)
adds five matched recordings and three complete-fall videos. Its standalone 3D
viewer has recorded foot-load, centre-of-mass velocity and trunk-tilt charts,
with whole-run or three-second views around the playhead. Browser checks compare
displayed values to the saved telemetry. These are frozen-controller diagnostics;
the separate readout-search candidate failed calm development gates.

The completed [learning review](../artifacts/learning-review-20261101/index.html)
adds six synchronized native clips and a
[12-run viewer](../artifacts/three-viewer-learning-20261101/index.html), including
matched gains and regressions from both searches and the 350k endpoint's calm
failure. The retained 300k controller is unchanged. All 7,120 frames are retained
in the standalone viewer; native video replay state error is zero and selected
falls include their 1.5-second aftermath. Browser checks cover all cameras, force
events, graph/search labels and physical chart values. The first comparison pair
stayed within 0.0008 s in the half-speed playback check. This remains recorded-run
inspection, not a live interactive policy demo.

The [biomechanics review](../artifacts/biomechanical-review-20261101/index.html)
adds a verified [16-run viewer](../artifacts/three-viewer-biomechanical-v2-20261101/index.html)
with **10,094 recorded frames**: matched gains/regressions for both new candidates,
an explicit gentle-sequence regression pair, and separately labelled teacher
short/long impulse examples. All selected falls include the 1.5 s aftermath.
The viewer identifies retained-parent versus experimental-candidate recordings,
links the full outcome table and native momentum/force plots, and preserves the
wide/chase/orbit cameras and measurement charts. Software-browser checks passed
all sixteen pose checks, camera controls, force markers and chart values with no
external requests or JavaScript exceptions. Exported pose error stays below 1e-6 m.
The standalone HTML is about 87 MB. This is recorded-run review, not a new live
policy demo. The old 14-run export remains archived; use the linked version above.

## Three deliverables

The [native/GPU comparison](../artifacts/mjwarp-review-20261102/index.html) adds
eight paired replays / 2,943 frames in a 23.5 MB standalone viewer. Four runs use
an explicit pose-only backend format; their recorded qpos/qvel/activation values
are restored exactly without inventing native integration states or contact-force
measurements. Backend labels, disabled unavailable charts, all camera controls,
force events and complete falls are browser-verified. Native state-based replays
remain supported and were checked in the same mixed export. GPU fall and native
push screenshots were visually inspected. This is recorded compatibility evidence,
not a live demo or a new learned recovery.

The [2 November review](../artifacts/recovery-review-20261102/index.html) and
[27-run viewer](../artifacts/three-viewer-recovery-v2-20261102/index.html) contain
17,533 recorded frames, including both rejected candidates' selected improvements
and regressions, teacher interventions and six matched calm controls. Each aligned
run offers horizontal momentum-error, net angular-momentum and signed regional
contribution charts. Timed takeovers have an event marker and explicit fly/teacher
HUD state. Browser tests compare displayed values with saved telemetry and verify
regional sums, marker times, full falls, all cameras and stored-pose fidelity.
Legacy runs disable the unavailable aligned charts. The standalone HTML is
156.6 MB; no external requests or JavaScript exceptions occurred. Screenshot
inspection confirmed the new charts and takeover labels. Physics was not rerun
when repairing missing calm-parent export manifests.

| Layer | User experience | First useful milestone |
| --- | --- | --- |
| Run review | Open an index, compare checkpoints, watch selected episodes and events | Teacher reproduction and first fly-policy walking |
| Replay inspection | Pause, scrub, change camera, and inspect synchronized observations/actions/contacts | First control or perception failures |
| Live demo | Move a swatter, change a scene, and observe a fixed policy respond | Useful room navigation and threat response |

All three should consume the same episode metadata and recording conventions.
High-quality audience rendering can be added without changing the actor's input.

## First review page

Generate a lightweight local HTML index for each evaluation batch, with portable
videos and data alongside it. Start with ordinary video playback and simple
plots; add linked timelines and richer inspection when the recording format works.

Each checkpoint entry should show:

- Training step, model version, body variant, and task stage.
- Evaluation configuration, seed set, and whether it is comparable to prior runs.
- Main metrics and changes against a selected earlier checkpoint or teacher.
- A small set of labeled episode clips, with full episodes available.
- Selection reason: typical, successful, failed, new issue, or manually bookmarked.
- Links to an episode's event trace, configuration, and eventual replay inspector.

The first useful output is a side-by-side teacher/student walking comparison on
the same initial conditions, with a pose-reference overlay where appropriate.
Review must remain useful before room vision, realistic materials, or gestures
exist.

## Selecting runs without hiding regressions

Use an evaluation worker loading an immutable completed checkpoint. Avoid rendering
audience videos across every training environment. Rendering the actor's required
visual observations remains part of the training workload.

Proposed starting schedule:

- Evaluate at a milestone/checkpoint interval, initially around every 1–5M
  environment decisions, plus explicit user requests. Tune this after measuring
  runtime rather than recording on every optimization update.
- Use a small fixed regression suite, for example six phase-appropriate scenarios,
  and a similarly small rotating scenario sample.
- Compare checkpoints on identical scenarios and seeds. Show policy sampling mode
  and noise settings; matching seeds alone does not make trajectories identical.
- Keep a separate final test set apart from scenarios repeatedly inspected during
  development.
- Publish a typical run, a strong run, a poor run, and representative new failure
  types. Keep the selection rule and the entire evaluation summary visible.
- Let the user bookmark a run or event for continued comparison.

Only introduce scenarios relevant to the current training stage. A useful eventual
suite covers straight walking, speed transitions, turns through an opening,
glass-versus-opening choices, approaching swatters, and post-impact recovery.
Gesture scenarios are added last.

A bounded queue should prevent evaluation/render jobs from accumulating faster than
they complete. Coalesce routine requests to the latest checkpoint when necessary,
while preserving explicitly bookmarked evaluations. Keep evaluation overhead
within a measured budget, provisionally 5–10% of training wall time when sharing
hardware.

## Episode view

The main view should emphasize behaviour, with diagnostics available on demand:

| View | Purpose |
| --- | --- |
| Audience camera | Read the character's movement and interaction with the room |
| Exact actor RGB inset | See the image actually consumed for the displayed policy action |
| Top-down path | Find loops, missed openings, repeated pane contacts, and escape routes |
| Timeline | Jump to contacts, falls, transitions, exits, and gestures |
| Selected traces | Explain movement quality, task progress, and control saturation |

Provide orbit, follow, side, front, and top-down audience cameras. Audience camera
changes must not move the actor's camera. Show the actor RGB inset enlarged with
nearest-neighbor display scaling by default so its pixels are inspectable.

Useful controls include play/pause, slow motion, frame/action-step advance, jump to
event, and synchronized comparison with another checkpoint. Support event-aligned
comparison for impacts and starts as well as comparison by elapsed simulation
time. When two runs diverge, do not imply they still share an identical world state.

For perception debugging, offer the simplified view before filtering alongside the
actual processed input, explicitly labeled. Preserve the original noisy tensor:
rerendering a clean image from the same pose does not show what the actor saw.

## Diagnostics by training stage

| Stage or symptom | Most useful visual evidence |
| --- | --- |
| Walking imitation | Reference/actual pose overlay, torso tilt, feet/contact timing, tracking error |
| Turning and transitions | Desired/actual speed and yaw rate, foot placement, falls, activation saturation |
| Window or doorway trouble | RGB history, top-down path, physical contact markers, time without progress |
| Swatter avoidance | Threat motion, action/velocity changes, actual hit times, minimum separation |
| Impact recovery | Contact location/impulse, torso attitude, recovery interval, return to useful movement |
| Gestures | Time since hit, hand/arm pose, target sequence, gesture timing, balance disturbance |
| Numerical or training failure | Non-finite values, reset/termination reason, clipped actions, neural-state norms |

Expose per-term reward traces where useful. A rising total reward can conceal
worsening falls or a policy exploiting one term.

Diagnostic maps may label walls, glass, openings, and threats for the human. Keep
those labels and overlays outside the actor observation path. An event like
"pane contact" can be measured from physics. "Mistook a swatter for a poster" is
an interpretation to investigate using the image/action history, not an automatic
ground-truth event label.

If neural activity is shown, start with selected populations and motor readouts.
Label the plotted quantity: rate, spike count, graph-feature norm, or another
defined value. An activation animation alone does not explain a decision.

## Recording and synchronization

Use simulation time as the shared timeline, with wall time recorded separately for
performance. Every observation, action, contact, diagnostic sample, and rendered
frame needs its simulation timestamp or interval.

At a control step, distinguish the observation consumed at time `t`, the action
issued from it, and the resulting interval ending at `t_next`. If vision updates
less often than motor control, show which earlier image was held and its age. Log
any deliberate sensor or action delay. Interpolate audience motion for display if
needed, while preserving discrete actor-input timing.

For selected episodes, retain:

| Artifact | Required contents |
| --- | --- |
| Manifest | Checkpoint hash, code/data/model versions, task/config, hardware/backend, seeds, policy sampling mode, termination reason |
| State timeline | Body state, world-object state, controls, and enough scene description for visualization |
| Actor observations | Actual post-processing tensors and timestamps, including relevant body/contact inputs |
| Actions and metrics | Applied muscle commands, selected controller outputs, reward terms, task measures |
| Event log | Contacts, failures, exits, interventions, and bookmarks with timestamps |
| Replay snapshots | Complete continuation state at selected points when branching is supported |
| Review media | Audience video, actor-view preview, thumbnails, and optional diagnostic video |

Store actor tensors losslessly at their real dtype when exact reconstruction is
needed. A convenient RGB preview or compressed video is an additional viewing
artifact; it may not preserve normalized/noisy floating-point input exactly.

Capture contact events at the simulation's contact-processing rate even when video
is slower. Brief hits must not disappear between recorded video frames. A bounded
pre-event buffer can retain several seconds before a failure and a short period
after it. Always retain full episode metrics; keep complete replay data for a
limited number of selected runs and bookmarked events.

## Replay has two different meanings

**Recorded playback** displays stored states and observations. It supports scrub,
camera changes, and rerendering without rerunning the policy. It should reproduce
the recorded trajectory visually. Any intermediate interpolation is for display.

**Resuming or branching** restarts physics and policy computation from a snapshot.
It needs more than positions and a random seed: include velocities, muscle state,
relevant integration/control state, neural hidden state, sensor/delay history,
normalization state, random-generator states, and task/contact memory. Preserve
dynamic scene edits and model settings such as door or collision changes too.
Check restored behaviour on the pinned implementation before claiming repeatable
continuation; different hardware/backends may diverge.

MuJoCo provides state-copy APIs that can help capture simulator state, but the
application must also preserve policy and task state.
[State API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-getstate)

## Viewer implementation path

1. **Offline review:** headless evaluation, compact state/observation logging,
   generated videos, and a local HTML index.
2. **Local inspector:** a MuJoCo viewer backed by recorded state, with camera and
   physics overlays. Add synchronized trace/actor-image panels as needed.
3. **Local live demo:** a dedicated inference/simulation process using a pinned
   checkpoint and the same observation pipeline.
4. **Optional browser interaction:** a thin client displays frames/telemetry and
   sends interaction commands to the simulation process. Decide transport and
   rendering architecture after local latency is measured.

MuJoCo's Python package supplies a passive viewer where the application owns the
simulation loop and synchronizes the display. Its visualization facilities include
cameras and contact/force diagnostics. These are useful foundations; the review
index, timeline, recorder, and demo controls remain application work.
[Python viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer),
[Visualization facilities](https://mujoco.readthedocs.io/en/stable/programming/visualization.html)

## Interactive demo controls

Start with a fixed trained checkpoint and a single character. Proposed controls:

- Reset the same scenario/seed or generate another room.
- Move and swing a swatter through a bounded motion target.
- Change the poster or move it within the room.
- Open/close a modeled door through a defined scene action.
- Adjust supported blur/noise/colour settings, with the active configuration shown.
- Pause, slow simulation time, single-step, and switch audience camera.
- Save the current episode or bookmark the last few seconds.
- Switch checkpoints at an episode boundary with policy state reset.

Apply input commands at defined simulation boundaries, and log them. Swatter
movement should produce physical contact through a controlled trajectory; avoid
unrecorded pose jumps that create misleading impacts. Paused scene editing can be
a separate mode followed by a reset.

Resolution or other settings that change policy input shape require a compatible
checkpoint or an explicit preprocessing rule. Treat changes outside the training
distribution as experiments. Interactive interventions should not contaminate
the fixed regression metrics.

Keep display rate separate from physics, control, and visual-observation rates.
A provisional presentation target is 30 FPS; measure both frame pacing and
input-to-response latency. If computation cannot sustain real time, expose the
actual simulation speed and permit slower interaction. Dropping audience frames
should not change the actor's vision schedule or physics timestep.

For remote/browser demos, use bounded queues and timestamps to avoid accumulating
stale swatter commands. The first version need not move physics or the brain into
the browser. Record interaction traces so a noteworthy session can be inspected
with the same tools as a training evaluation.

## Suggested artifact layout

The following is a proposed layout under a configured persistent artifact root,
not a set of files already generated:

```text
run-id/
  config.json
  checkpoints/
  evaluations/
    checkpoint-id/
      manifest.json
      metrics.json
      index.html
      episode-id/
        manifest.json
        events.jsonl
        traces.npz
        actor_observations.npz
        replay_states.npz
        snapshots/
        audience.mp4
        actor_preview.mp4
```

Array formats and compression should be chosen after profiling. For large neural
states, chunked storage may be preferable to one archive. Reference immutable model
assets/checkpoints by hash rather than duplicating them for every clip. Keep
generated artifacts out of source-control history when implementation begins.

## Acceptance checks

- A teacher and student episode can be compared before room work begins.
- A selected failure can be opened, paused before the event, and inspected with
  the actual actor observation and corresponding action.
- Contact markers, images, metrics, and body state use consistent timestamps.
- Changing audience camera/overlays leaves actor observations and physics alone.
- Comparisons identify changed configurations and do not silently mix task stages.
- Playback remains available even if exact branch/resume is unsupported.
- A live intervention is timestamped and appears in subsequent replay.
- Rendering/evaluation overhead and storage are bounded and measured.
- Live, slowed simulation, and recorded playback are visibly distinguishable.

## 2 November: measured GPU batch replays

The [eight-run batch viewer](../artifacts/three-viewer-warp-batch-20261102/index.html)
is verified with 2,116 actual recorded frames and complete selected falls. It
pairs four/sixteen-world starts, with fixed, chase and mouse cameras. The
sixteen-world traces include actual GPU contact loads and current-state COM,
whole-body angular momentum and signed arm/trunk/leg contributions. Contact
samples precede the integration state by 2 ms and the chart says so. Initial
force samples are absent and displayed as unavailable, not zero; chart paths
break at missing samples. Four-world momentum charts remain disabled because
those traces lack the required caches. Both measurement versions are explicitly
recognized. Browser checks cover availability, displayed values and missing
loads in addition to poses, cameras, pushes, falls and playback.

The [review page](../artifacts/warp-batch-review-20261102/index.html) links the
PNG/SVG mechanics and throughput plots and the full audit. The unchanged retained
controller and GPU physics are labelled; these are short compatibility runs,
not a newly trained recovery policy. Display poses are not resumable integration
states. The corrected decoder reads canonical contact geometry IDs, as recorded
in [progress](progress.md); no native force solve supplies GPU telemetry.


## 2 November afternoon: top-down mechanics inspector

The viewer source now adds a collapsible COM/foot-support canvas beside the time
charts. It uses recorded current COM and foot origins, the last solver's loaded
foot-contact hull and all-contact centre of pressure, plus the existing approximate
braking CMP. Coordinates share one metre scale in COM-centred world axes. Foot
origins are not treated as a support polygon, and unloaded feet are outlined.
The braking marker is explicitly not a reachable foot-landing target. Missing GPU
reset contacts and invalid pendulum approximations remain unavailable.

Basic native/unsolved-contact/invalid-target checks pass. Both the new
[twelve-run learning viewer](../artifacts/three-viewer-impact-learning-20261102/index.html)
and [eight-run timing viewer](../artifacts/three-viewer-timing-20261102/index.html)
passed actual-browser verification on 2 November at 19:10. Displayed coordinates
match recorded measurements and X/Y use equal metric scaling. Inspected exported
support-map and full-fall screenshots. Older standalone exports remain unchanged.
The learning selection explicitly includes matched short shoulder jabs and longer
back shoves as well as gains/regressions from repeated pushes.

The later [19-run controller comparison](../artifacts/impact-comparison-review-20261102/index.html),
[12-run upper-body interventions](../artifacts/impact-mechanics-review-20261102/index.html),
and [17-run readout comparison](../artifacts/readout-learning-review-20261102/index.html)
also pass actual browser checks. Full selected falls, correct source poses,
support-map values, force intervals and camera controls are retained. Readout
adaptation has a distinct label from the earlier extra-input controller, and the
browser check verifies that distinction. The mechanics interventions specifically
use the earlier supervised input fit; do not attribute them to the new readout.

The upcoming readout RL review additionally compares against its supervised
initializer. Its tables and run descriptions must distinguish inherited gains
over original 300k from any further improvement produced by RL.


### 4 November local mechanics and sensory reviews

The [24-run temporal-coordinate review](../artifacts/prefix-coordinate-temporal-20261104-review/index.html)
passes browser checks and preserves gains, regressions and full falls, including
candidate103's fall at9.80s and1.5s aftermath. The candidate was rejected.
The [action-authority plots](../artifacts/verification/coordinate-authority-20261104/index.html)
and [all twelve short contact traces](../artifacts/verification/coordinate-authority-20261104/contact-review/index.html)
show every signed intervention against its zero branch. Both pages passed actual
software-browser image/layout checks. The short audit is not a step-recovery viewer.
The [combined feedback diagnostic](../artifacts/verification/foot-feedback-diagnostics-20261104/index.html)
shows original/history/additive/separate-pass measurements with explicit supplied-
signal labels. Its plot and actual software-browser screenshot were inspected;
all local links exist, with no overflow, script errors or external requests.
It is not a comparison of walking policies.
No simulation was rerun to make these plots. Native zero-actor qualification
recordings remain engineering artifacts because their physical trajectories are
identical to the already available parent replays.


## 5 November2026 — software-browser startup diagnostic

The60-run student-state gallery passes all clip,playback and camera checks in
softwareChrome over loopbackHTTP. Local-file and additional fresh browser launches
have intermittently stalled after navigation,without DOMContentLoaded or the new
load event. A captured live scope had memory.current589,348,864 bytes,peak605,351,936,
with zero max/OOM events under1GiB; this attempt's stall was not a cgroup OOM.
Do not claim a general root cause or that changing transport fixes every startup.

The checker saves bounded CDP lifecycle/failure events,JS exceptions,network URLs
and browser stderr on failure. `HUMAN_FLY_BROWSER_HTTP=1` serves only index.html
on an ephemeral127.0.0.1 port; it closes the server with the browser. Other network
origins remain forbidden. The original local-file path remains selectable.
Initial-foreground-tab and background scheduling flags are engineering hypotheses,
not a proven cure. The flags follow
[Google's Chrome tooling defaults](https://github.com/GoogleChrome/chrome-launcher/blob/main/src/flags.ts).
Preserve failed attempts,rerun only missing UI checks,and never repeat physics for
a browser startup failure. The simulation's gates remain unchanged.
