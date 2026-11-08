# Human Fly room prototype

A manual **kinematic stand-in**, independent of the muscle-control learner.
There is no learned visual policy, applied physical force or recovery controller.

Build with the already pinned viewer dependencies:

```bash
cd web/viewer
aira confine -- npm run build:game
```

Open `web/game/index.html` in a browser. Click the room, use W/S to move and A/D
to turn. Hold the mouse button to position the swatter. The open door is at the
left of the north wall; the glass door and window remain solid. Pause, single-step,
scrub, replay and download the episode with controller identity and all commands.
The full placeholder fall is visible; resetting is explicit.

The first-person 64×64 RGB camera has deterministic per-tick noise. It is displayed,
not used to steer the walker. Wide/chase/orbit views are for the audience. The shared
box list drives collision and rendering, matching the room calibration's openings.
This kinematic collision model is not MuJoCo contact mechanics.

`simulation.test.mjs` covers collision, 20 fixed seeded fixture exits, exact replay
including a swatter fall, and deterministic sensor noise. Those fixture exits do not
measure learned navigation. `browser-check.mjs` checks the built UI in software
SwiftShader and saves screenshots for separate visual inspection. Input-to-command
latency is shown after real keyboard/pointer input; command-to-render latency and
the 10 Hz perception/controller interface remain unfinished acceptance items.

No GPU permission is implied by the browser test. Its Chrome command explicitly
uses software rendering; interactive use follows the project's current resource rules.

On 8 November at 10:50, all six software-browser checks passed and the wide,
glass-contact and full-fall screenshots were visually accepted. Earlier startup
failures are preserved. This is acceptance of the labeled manual prototype only.
