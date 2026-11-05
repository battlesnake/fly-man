# Implemented room and RGB calibration fixture

Open the [local calibration viewer](../artifacts/vision/room-calibration/index.html)
to compare the material preview, simplified render and enlarged actor image.
Switch between level/tilted cameras and near/far swatter/poster examples; toggle
sensor noise and pixel smoothing. This is a separate fixture, **not a human
navigating a room**. The walking controller does not yet receive camera images.

The room contains one open doorway, one closed glazed doorway, one glazed window,
horizontal wall bands, a movable swatter proxy and a movable poster panel. Both
appearance passes use the same MuJoCo geometry, camera, transforms and collision
flags. Only surface colours change. The material preview remains simple placeholder
art, without a realistic room or fly photograph.

## Sensor settings

| Setting | Implemented value |
| --- | --- |
| Render | 256×256 RGB, 70° vertical field of view |
| Camera | Fixed 1.6 m height; level and 0.15 rad roll examples |
| Blur | Pillow Gaussian blur, radius 1.2 source pixels |
| Reduction | BOX area averaging to 64×64 |
| Noise | Independent uniform noise per pixel/channel, bounded ±2/255 |
| Output | Clipped float32 RGB in [0,1], saved exactly as `.npy` |
| Colour space | Renderer display RGB; no linear-light conversion |
| Rendering | CPU OSMesa, shadows disabled in both passes |

The PNG preview rounds the float sensor to eight bits. Training integration should
consume the float array, not accidentally re-read the preview. Noise is generated
with explicit seeds; a persistent seeded generator will produce temporal sequences
when the sensor is connected to an environment. Current examples are still images.
These are authored engineering settings, not measured properties of fly vision.

## Verified evidence

The [manifest](../artifacts/vision/room-calibration/manifest.json) records hashes,
versions, settings, timings and checks. A 0.12 m sphere placed at the opening had
no contact; at the glass door, glass window and solid wall it contacted the intended
geometry. This verifies local collision proxies through MuJoCo collision detection;
it does not verify a human traversing the doorway or reacting to an impact.

All six paired appearance passes left the full integration state unchanged.
A swatter wholly behind a solid wall produced exactly the same image as an absent
swatter. Repeating a sensor seed produced bit-identical float input. Unit checks
cover area averaging, source immutability and noise bounds/reproducibility.

At 2 m, swapping the swatter and poster changed 256 sensor pixels and produced
full-image RGB mean absolute difference 0.00568 on the clean eight-bit previews.
At 6 m it changed 46 pixels, with difference 0.000832. The objects differ in both
colour and shape. This demonstrates less image evidence at distance; it is **not
a measured classification error or learned behavioural confusion**.

The median simplified render was **1.87 ms**, over five frames after the first
case. This tiny room has no human mesh, physics stepping, policy, video encoding or
training work in that timing. Do not equate it with full interactive-demo latency.

## Reproduce and extend

The CPU environment in `requirements-stage0.lock` already contains the required
packages. During the authorized window:

```bash
aira confine --name human-fly-vision --owner human-fly --memory-max 2G --timeout 240s -- \
  python -B -m human_fly.runtime --seconds 180 -- \
  .venv/bin/python -m scripts.calibrate_vision --output artifacts/vision/room-calibration-repeat
```

The export deliberately refuses to overwrite an existing result directory. Keep
prior calibration artifacts when changing settings. The first failed export
(`room-calibration-failed-0443`) records a corrected MuJoCo attribute error and is
not a successful calibration.

Implementation: [sensor](../human_fly/vision.py),
[room geometry](../human_fly/room_fixture.py),
[calibration export](../scripts/calibrate_vision.py).

Next integrate this scene with the human model, attach the actor camera to the
body, and verify human contact masks and camera timing. Start with scripted camera
motion to measure stripe survival, glass cues and frame-to-frame noise before
training a visual actor. Turning and sustained motor control remain prerequisites
for a useful escape task. No hidden object records should enter the actor input.
