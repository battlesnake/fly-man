# Three.js recorded-run viewer

The [privileged teacher baseline gallery](../artifacts/review/common-teacher-20261106-recovered-1/viewer/index.html)
adds 40 matched clips from ten selected physical cases, alongside all-case outcome
plots. It pairs the reference-fed teacher with the first declared 160k-row student
seed, including successes, full falls and separate teacher-coordinate failures.
All 40 ordinary/final software-browser checks passed; selected images and plots
were inspected. This is a feasibility comparison, not a fair architecture test or
new recovery result. No new physics was run to build it.

Current matched phase-free comparisons (6 November):

| Teacher rows | Seed 61106111 | Seed 61106112 | Seed 61106113 |
| ---: | --- | --- | --- |
| 16,000 | [Replays](../artifacts/repertoire/common-students-20261106/comparisons/16000-61106111/index.html) | [Replays](../artifacts/repertoire/common-students-20261106/comparisons/16000-61106112/index.html) | [Replays](../artifacts/repertoire/common-students-20261106/comparisons/16000-61106113/index.html) |
| 160,000 | [Replays](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106111-v2/index.html) | [Replays](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106112/index.html) | [Replays](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106113/index.html) |
| 1,600,000 | [Replays](../artifacts/repertoire/common-students-20261106/large-dose/comparisons/1600000-61106111/index.html) | [Replays](../artifacts/repertoire/common-students-20261106/large-dose/comparisons/1600000-61106112/index.html) | [Replays](../artifacts/repertoire/common-students-20261106/large-dose/comparisons/1600000-61106113/index.html) |

The [complete 27-model table](../artifacts/repertoire/common-students-20261106/comparisons/all-27/summary.md) keeps all three seeds and five conditions.

Each linked gallery contains 500-case-per-model outcome curves and 15 selected,
matched full-fall replays for the graph, MLP and GRU. All linked galleries passed
software-browser ordinary/final-frame checks and selected visual inspection.
The controls share training data, exposure, physical cases and disturbance schedules.
There are no 30-second survivors. Selection highlights longer falls; it is not a
random sample or evidence of robust recovery or anatomical wiring advantage.

The recorded mechanics include force, COM/velocity/momentum, toe/heel clearance
and foot loads. Loads are the final solver sample 2 ms before the displayed state;
green markers are a load display, not a recovery classifier. Use the timeline to
inspect forces and complete fall tails. Earlier browser startup failures remain
preserved. See [current status](status.md) and [progress](progress.md).

**GPU physics comparison, 2 November:** the
[eight paired replays](../artifacts/three-viewer-mjwarp-20261102/index.html) and
[results page](../artifacts/mjwarp-review-20261102/index.html) compare unchanged
teacher/fly controllers across native and Warp physics. The standalone viewer
contains 2,943 frames in 23.5 MB, including complete fall tails. GPU runs are
labelled in the selector and subtitle; they restore recorded poses for display,
not resumable native states. Unrecorded momentum/load charts are disabled.
All eight browser pose checks, force markers and camera controls passed, with
no external requests or JavaScript exceptions. No improved recovery is implied
by a longer GPU survival time; native evaluation remains authoritative.

**Recovery mechanics, 2 November:** open the
[27-run viewer](../artifacts/three-viewer-recovery-v2-20261102/index.html) or its
[complete results review](../artifacts/recovery-review-20261102/index.html).
It includes selected candidate gains and regressions, full falls, teacher rescues
and matched calm controls. For aligned recordings, select momentum error, net
angular momentum or signed arm/trunk/leg contributions in the chart menu. The
regional contributions share the whole-body COM and sum to the net value. Choose
the three-second chart window and scrub around a force or takeover marker.
The takeover button jumps to the recorded handoff, and the HUD identifies which
controller supplies muscle commands. These are recorded teacher interventions,
not new fly recovery skills. All 27 runs and their chart values were browser-
checked; the standalone file is 156.6 MB and may take a moment to open.

The smaller [supervised balance-input viewer](../artifacts/three-viewer-supervised-balance-20261102/index.html)
contains four matched runs / 2,376 frames in 21.1 MB. It shows the largest tiny-push
gain and the calm regression that rejected the frozen-gait fit, with complete
recorded falls and the same momentum charts. Its
[review table](../artifacts/supervised-balance-review-20261102/index.html) includes
all twelve trials. These selected gains do not establish strong-shove recovery.

**Learning comparisons, 1 November:** open the
[12-run viewer](../artifacts/three-viewer-learning-20261101/index.html) or
[six synchronized videos](../artifacts/learning-review-20261101/index.html).
The 38.0 MB standalone viewer retains 7,120 recorded frames. It includes matched
small-push gains, back-shove and calm regressions, a survival without established
recovery, the rejected 350k continuation, and an existing very-strong-shove fall.
All new candidates failed retention gates; the 300k initializer is unchanged.
The full-trial comparison plot on the video page includes every development start;
vertical bars show mean pre-fall time. The selected clips are examples, not success
rates. Browser checks verified all twelve geometries, cameras, playback and measured
charts; all six native clips have zero recorded-state replay error and full falls.

**New diagnostics, 1 November:** open the
[five-run frozen-noise viewer](../artifacts/three-viewer-exploration-20261101/index.html)
or [three matched videos](../artifacts/exploration-review-20261101/index.html).
These are unchanged-controller comparisons, including a helpful noisy trial and
a calm regression; they are not a new trained policy. The standalone viewer is
22.4 MB and retains all 3,915 recorded frames. Selected falls include the full
saved 1.5-second aftermath.

Below playback, choose **Foot loads**, **Centre-of-mass velocity**, **Trunk tilt**
or joint tracking error. Use **3 seconds around playhead** to inspect a push
without a later impact dominating the scale. Axes rescale to the visible interval;
the displayed numbers come from the selected recorded frame. Gold shading marks
applied push intervals. Foot loads are solver samples, not an extra-step classifier.
The trunk angle uses the pelvis-to-chest axis. World-X/Y velocity is appropriate
to these straight-walk trials. Browser checks verified each readout, the moving
time window, force markers and all existing camera/playback controls.

**Retained-controller review, 31 October:** open the
[17-run articulated viewer](../artifacts/three-viewer-qualified-20261031/index.html)
or [seven synchronized videos](../artifacts/qualified-review-20261031/index.html).
The viewer includes a 30-second six-pulse survivor, matched full/upper/arm feedback
comparisons, and complete stronger-shove failures. It is a standalone 57.7 MB HTML
file with the same fixed, chase and mouse-orbit controls. No server is needed.
The comparison page includes all-trial development and contact-timing plots.
See [progress](progress.md) for survival versus sustained recovery, and for the
limits of the foot-contact examples. The **1 November collision-clearance/load
audit** found that the previously highlighted 140 ms earlier contact does not
meet the added load-bearing criteria; the next qualified landing is 20 ms later
than calm. The [contact zoom](../artifacts/verification/recovery-steps-20261101/seed-111-contact-zoom.png)
shows the recorded evidence. Do not read that earlier contact as an established
quick recovery step. The historical descriptions
below cover older exports, some of which use the rigid-upper-body model.

The newer [balance viewer](../artifacts/three-viewer-balance/index.html) contains
all twenty original matched development diagnostics plus five training-pilot
comparisons: both shoulders, forward/backward
pushes, different durations, gentle wind, and natural continuations through falls.
[Annotated videos](../artifacts/balance-review/index.html) include the full selected
episodes and 1.5 seconds after detected ground-contact falls. Jump buttons mark
pushes, the original tracking limit, and physical falls. Yellow arrows mark pushes;
cyan arrows mark wind. Arrow tips show application points, with illustrative lengths.
See [forces and recording criteria](balance-disturbances.md).
This expanded file is about 131 MB, with 11,427 recorded control-step frames;
only the selected run and one cached run are decompressed at a time.

Open [Walking lab](../artifacts/three-viewer/index.html) directly in a desktop
browser. The standalone HTML contains the pinned Three.js bundle, geometry and
recorded motion; it needs no server, installation or network connection. The file
is about 65 MB because it includes all nine runs. Decoding is lazy per selected
run, with at most two decoded runs retained in the application cache.

## Controls

- **Run:** choose best/typical walks, the 24.34 s and 13.58 s tracking failures,
  three successful pushed walks, a matching teacher push trial, or an early
  tracking failure.
- **Fixed wide:** a stationary camera fitted to the entire recorded path.
- **Close chase:** follows the body at a fixed offset, suitable for these straight
  walks. It does not alter physical poses or timing.
- **Mouse orbit:** left-drag to rotate, wheel to zoom, right-drag to pan. The
  checkbox chooses whether the camera target follows the body or stays fixed.
- **Play / speed / timeline:** play at 0.25–4×, scrub, or advance exactly one
  recorded control step. Optional looping returns to the start. Space and arrow
  keys work when focus is outside a form control.
- **Overlays:** muscle paths, gold reference skeleton, trajectory and push arrow.
  Event buttons jump to the push or first recorded tracking-limit crossing.

The chart shows original joint tracking error and its 0.06 threshold. Push trials
apply 20 N along world Y to the pelvis from 1.00 through 1.10 seconds (2 N·s).
The arrow is visible during that applied-force interval. Recorded failure clips
end at the tracking threshold; they do not show whether the body would recover
or fall afterward. The gold skeleton is the preceding action interval's target,
with the first action target used at the initial frame.

## What is rendered

The viewer exports **132 bone mesh instances**, fourteen additional visible capsule
geometries, and the dynamic muscle/tendon capsule paths from the same pinned
MS-Human model used by the saved physical simulations. It has no skin mesh.
Red paths indicate muscle geometry, not activation or fly-neuron activity.
Procedural floor, grid, lighting and path overlays are presentation elements.

MuJoCo integration states are restored and forwarded to recompute transforms;
neither the controller nor physics stepping runs during export/playback. Every
saved control step is retained, totalling **5,579 frames across nine runs**.
The browser displays recorded poses without interpolating new physical states.
Display rendering is capped at 30 frames/s, is idle while paused unless a view
changes, and playback pauses when the tab is hidden. These are responsiveness
measures, not proof of a particular GPU utilization.

Export checks compare qpos, qvel and muscle activation bit for bit with the source
trace at every frame. Body poses are packed as float32; maximum observed packing
difference is 9.54e-7. Explicit local-to-world transforms differ from MuJoCo by at
most 9.03e-7 in their matrix/position components, below the documented 2e-6 bound.
Browser verification separately compares sampled transformed mesh vertices with
MuJoCo's native world coordinates, using a 1e-5 m tolerance.

The [export manifest](../artifacts/three-viewer/manifest.json) records source hashes,
asset pins, selected episodes and timings. The browser verification report and
screenshots are saved alongside it. Existing MP4s remain accessible through
[Videos & all results](../artifacts/review/index.html).

## Rebuild

The UI is in `web/viewer/`; Three.js 0.180.0 and esbuild 0.25.10 are pinned in its
package files. Install dependencies with AIRA confinement and the scratch cache:

```bash
cd web/viewer
aira confine --name human-fly-viewer-deps --owner human-fly --memory-max 1G --timeout 240s -- \
  npm ci --ignore-scripts --no-audit --no-fund --cache /home/mark/tmp/human-fly/cache/npm
cd ../..
aira confine --name human-fly-viewer-export --owner human-fly --memory-max 3G --timeout 1200s -- \
  python -B -m human_fly.runtime --verify-cpu --seconds 1140 -- \
  .venv/bin/python -m scripts.build_three_viewer
```

The export refuses to overwrite the existing result directory. Preserve that
directory before rebuilding, or use `human_fly.three_export --output NEW_PATH`
after `npm run build`. Static navigation links assume an output folder immediately
under `artifacts/`. Selections are explicit in
[viewer-runs.json](../configs/viewer-runs.json).

The browser checker uses Chrome with SwiftShader and verifies that software backend,
plus the runtime's zero-VRAM monitoring. It does not start a persistent service:

```bash
aira confine --name human-fly-viewer-check --owner human-fly --memory-max 2G --timeout 360s -- \
  python -B -m human_fly.runtime --verify-cpu --seconds 300 -- \
  node scripts/check_three_viewer.mjs
```

Ordinary rendering and CPU work are authorized during the day. Intensive RTX 5080
work uses either the overnight window or the explicitly authorized paced daytime
mode. See [operation](overnight-operation.md).

Implementation references: [Three.js geometry](https://threejs.org/docs/pages/BufferGeometry.html),
[orbit controls](https://threejs.org/docs/pages/OrbitControls.html), and
[MuJoCo compiled mesh transforms](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh).

## Latest articulated-body review, 30 October

Open [the whole-body viewer](../artifacts/three-viewer-fullbody-v2/index.html)
directly in a browser, or [the seven-video comparison page](../artifacts/fullbody-review/index.html).
There is no server dependency. The older rigid-body pages above are retained.

The articulated export contains **35 runs and 20,708 recorded frames**, in a
**97.8 MB** standalone page. It opens on the fly's calm walk that falls at 34.38 s
and continues through 35.88 s. Other selections include right/left pushes,
extended back-shove failures, teacher controls, regressed RL candidates, and
matched torso/arm or shoulder/arm feedback interventions. Selected examples are
labelled for inspection; they do not replace aggregate development results.

The first three videos compare the same fly checkpoint, start and back shove.
Their checkboxes are initially selected for play-from-start; other clips can be
added or removed from the comparison. Half and quarter speed are available.
Playback is approximately synchronized by browser media clocks, not frame-locked;
the software-browser check measured 6.9 ms start skew. The 3D viewer supports
individual exact recorded control-step inspection.

All exported native qpos/qvel/act states match the source traces bit-for-bit;
all MP4 replay checks report zero native state/time error. The browser verified
all cameras, input controls, reference/force overlays, controller labels and
sampled mesh vertices (maximum error **1.89e-6 m**). Long-run fixed-camera fog
was corrected after visual inspection: the whole path stays visible. The UI
refresh verifies that the motion payload hash is unchanged. Screenshots and
browser reports accompany both pages. Tendon graphics are hidden, and the model
still lacks enabled arm/hand floor collisions.

## Repeated-push preparation, 30 October afternoon

Open [the repeated-push viewer](../artifacts/three-viewer-sequences-v2/index.html)
directly in a browser: **11 runs / 2,666 frames / 16.5 MB**. The first two fly
examples receive two differently timed pushes before falling; the next teacher
example receives three. Remaining selections compare seed 100 across gentle,
varied, strong and very strong tiers. Numbered event buttons jump to each applied
push. The full planned schedule is retained in metrics, but pushes scheduled after
the fall are cancelled. All selections include 1.5 seconds of fall aftermath.

These are existing-controller baseline failures, **not learned multi-push
recovery**. All 16 disturbed preparation trials fell; no successful complete
sequence was available to select. See [progress](progress.md) for the complete
two-seed comparison and [sequence design](multi-push-recovery.md) for force ranges.
All native states match bit-for-bit; software-browser checks passed cameras,
playback, force arrows and sampled geometry (maximum error 2.39e-7 m). The export
took 4.74 s, and its complete export/browser scope took 20.65 s with zero VRAM.
