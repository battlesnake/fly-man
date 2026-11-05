"""Render and verify a physical room fixture and the proposed small RGB sensor."""

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image

from human_fly.room_fixture import contact_checks, room_xml, set_appearance
from human_fly.runtime import ZONE
from human_fly.vision import VisionConfig, small_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/vision/room-calibration"))
    args = parser.parse_args()
    if os.environ.get("HUMAN_FLY_DEVICE") != "cpu":
        raise ValueError("Run through the CPU supervisor")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    xml = room_xml()
    (output / "room.xml").write_text(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    contacts = contact_checks(model, data)
    config = VisionConfig()
    renderer = mujoco.Renderer(model, height=256, width=256)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, state_spec))
    rows, timings = [], []
    original_positions = data.mocap_pos.copy()
    swatter = int(model.body("swatter").mocapid[0])
    poster = int(model.body("poster").mocapid[0])

    def render(camera="forward"):
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        return renderer.render().copy()

    try:
        cases = [("room", "forward", None, None), ("room-tilted", "tilted", None, None)]
        cases += [(f"{kind}-{distance}m", "forward", kind, distance)
                  for distance in (2, 6) for kind in ("swatter", "poster")]
        for index, (name, camera, kind, distance) in enumerate(cases):
            directory = output / name
            directory.mkdir()
            data.mocap_pos[:] = original_positions
            if kind:
                data.mocap_pos[:] = (0, 0, -5)
                data.mocap_pos[swatter if kind == "swatter" else poster] = (0, -3 + distance, 1.65)
            mujoco.mj_forward(model, data)
            mujoco.mj_getState(model, data, state, state_spec)
            before = state.copy()
            set_appearance(model, False)
            audience = render(camera)
            set_appearance(model, True)
            started = time.perf_counter()
            raw = render(camera)
            timings.append(time.perf_counter() - started)
            clean = small_rgb(raw, replace(config, noise_bound=0), np.random.default_rng(0))
            processed = small_rgb(raw, config, np.random.default_rng(700 + index))
            repeated = small_rgb(raw, config, np.random.default_rng(700 + index))
            np.testing.assert_array_equal(processed, repeated)
            mujoco.mj_getState(model, data, state, state_spec)
            np.testing.assert_array_equal(state, before)
            np.save(directory / "actor-input.npy", processed)
            for image_name, frame in (("material-preview", audience), ("semantic-raw", raw),
                                      ("actor-clean", np.rint(clean * 255).astype(np.uint8)),
                                      ("actor-noisy", np.rint(processed * 255).astype(np.uint8))):
                Image.fromarray(frame).save(directory / f"{image_name}.png")
            rows.append({"name": name, "camera": camera, "object": kind, "distance_m": distance,
                         "noise_seed": 700 + index, "state_unchanged": True,
                         "max_noise": float(np.abs(clean - processed).max()),
                         "actor_input_sha256": hashlib.sha256((directory / "actor-input.npy").read_bytes()).hexdigest()})
        # A fully wall-occluded object must not leak into the RGB observation.
        data.mocap_pos[:] = (0, 0, -5)
        empty = render()
        data.mocap_pos[swatter] = (3.5, 4.6, 1.65)
        occluded = render()
        np.testing.assert_array_equal(empty, occluded)
    finally:
        renderer.close()
    differences = {}
    for distance in (2, 6):
        a = np.asarray(Image.open(output / f"swatter-{distance}m/actor-clean.png"), dtype=float) / 255
        b = np.asarray(Image.open(output / f"poster-{distance}m/actor-clean.png"), dtype=float) / 255
        differences[f"{distance}m"] = {"full_image_rgb_mae": float(np.abs(a - b).mean()),
                                        "pixels_with_any_channel_difference": int(np.any(a != b, axis=2).sum())}
    report = {"created_at": datetime.now(ZONE).isoformat(), "sensor": config.manifest(),
              "render_size": [256, 256], "field_of_view_degrees": 70,
              "renderer": "MuJoCo OSMesa CPU, shadows disabled in both passes",
              "mujoco_version": mujoco.__version__, "numpy_version": np.__version__,
              "contacts": contacts, "fully_occluded_swatter_equals_absent": True,
              "cases": rows, "distance_pair_differences": differences,
              "median_semantic_render_seconds": float(np.median(timings[1:])),
              "timing_scope": "five frames after first case; no human mesh, physics, policy or encoding",
              "scope": "standalone room/sensor calibration, no human controller or visual policy; material preview is not a realistic audience scene",
              "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                (Path(__file__), Path("human_fly/room_fixture.py"), Path("human_fly/vision.py"))}}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    template = Path("human_fly/vision_review.html").read_text()
    (output / "index.html").write_text(template.replace("__CASES__", json.dumps(rows)))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
