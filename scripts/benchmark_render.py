"""Measure software rendering quality presets on the same recorded body states."""

import argparse
import json
from pathlib import Path
import resource
import statistics
import time

import mujoco
import numpy as np
from PIL import Image
import torch

from human_fly.stage0 import load_components, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/review/render-benchmark"))
    parser.add_argument("--viewport-buffer", action="store_true", help="Allocate the framebuffer at the requested 640x480 viewport")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    source = Path("artifacts/stage0/teacher-headless/seed-0/traces.npz")
    env, normalizer, _, _ = load_components("zero", False)
    results = []
    try:
        env.reset(seed=0)
        base = env.unwrapped
        if args.viewport_buffer:
            base.model.vis.global_.offwidth = 640
            base.model.vis.global_.offheight = 480
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.azimuth, camera.elevation, camera.distance = 45., -15., 4.
        with np.load(source) as trace:
            indices = np.linspace(0, len(trace["state_time"]) - 1, 11, dtype=int)
            for name, shadow, samples in (("original", 8192, 24), ("inspection", 1024, 2), ("fast", 512, 0)):
                base.model.vis.quality.shadowsize = shadow
                base.model.vis.quality.offsamples = samples
                before = time.perf_counter()
                renderer = mujoco.Renderer(base.model, height=480, width=640, max_geom=10000)
                setup = time.perf_counter() - before
                timings = []
                try:
                    for index in indices:
                        mujoco.mj_setState(base.model, base.data, trace["integration_state"][index],
                                          mujoco.mjtState.mjSTATE_INTEGRATION)
                        mujoco.mj_forward(base.model, base.data)
                        camera.lookat[:] = base.data.xpos[base.pelvis_id]
                        camera.lookat[2] = .95
                        state = np.empty(trace["integration_state"].shape[1])
                        after = np.empty_like(state)
                        mujoco.mj_getState(base.model, base.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
                        before = time.perf_counter()
                        renderer.update_scene(base.data, camera=camera)
                        frame = renderer.render()
                        timings.append(time.perf_counter() - before)
                        mujoco.mj_getState(base.model, base.data, after, mujoco.mjtState.mjSTATE_INTEGRATION)
                        if not np.array_equal(state, after):
                            raise AssertionError("Rendering changed integration state")
                        if index == indices[-1]:
                            Image.fromarray(frame).save(output / f"{name}.png")
                finally:
                    renderer.close()
                result = {"preset": name, "shadow_map": shadow, "requested_msaa_samples": samples,
                          "framebuffer": [int(base.model.vis.global_.offwidth), int(base.model.vis.global_.offheight)],
                          "setup_seconds": setup, "measured_frames": len(timings) - 1,
                          "median_frame_seconds": statistics.median(timings[1:]),
                          "mean_frame_seconds": statistics.mean(timings[1:]),
                          "state_unchanged": True}
                results.append(result)
                print(json.dumps(result), flush=True)
    finally:
        normalizer.close()
    report = {"source_trace_sha256": sha256(source), "source_sha256": sha256(Path(__file__)), "backend": "OSMesa software",
              "resolution": [640, 480], "warmup_frames_excluded_per_preset": 1, "results": results,
              "combined_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "scope": "short rendering benchmark, excluding video encoding and controller/physics stepping"}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
