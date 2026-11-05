"""Render recorded MuJoCo states from another camera, without stepping a policy."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from human_fly.disturbances import pulse_schedule
from human_fly.runtime import ZONE
from human_fly.stage0 import Video, load_components, sha256, source_manifest


CAMERAS = {"side": (90., -10., 3.8), "front": (0., -10., 3.8),
           "oblique": (45., -15., 4.0), "top": (90., -85., 4.0)}
QUALITY = {"original": (8192, 24), "inspection": (1024, 2), "fast": (512, 0)}


def render(args):
    if os.environ.get("HUMAN_FLY_DEVICE") != "cpu":
        raise ValueError("Replay requires the CPU runtime supervisor")
    if args.stride < 1:
        raise ValueError("Positive replay stride required")
    torch.set_num_threads(1)
    original = json.loads((args.episode.parent / "manifest.json").read_text())
    variant = original.get("body_variant", "legs")
    current = source_manifest(variant)
    for key in ("msgym_commit", "body_commit"):
        if current[key] != original[key]:
            raise ValueError(f"Replay asset mismatch: {key}")
    for key in ("configuration", "motion"):
        if current["files"][key]["sha256"] != original["files"][key]["sha256"]:
            raise ValueError(f"Replay input mismatch: {key}")
    metrics = json.loads((args.episode / "metrics.json").read_text())
    env, normalizer, _, _ = load_components("reference" if metrics["kinematic_play"] else "zero", False, variant=variant)
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = None
    video = None
    started = time.perf_counter()
    errors = {"qpos": 0., "qvel": 0., "act": 0., "time": 0.}
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15) if args.annotate else None
    try:
        env.reset(seed=metrics["seed"])
        base = env.unwrapped
        shadow, samples = QUALITY[args.quality]
        base.model.vis.quality.shadowsize = shadow
        base.model.vis.quality.offsamples = samples
        if args.quality != "original":
            base.model.vis.global_.offwidth = 640
            base.model.vis.global_.offheight = 480
        renderer = mujoco.Renderer(base.model, height=480, width=640, max_geom=10000)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.azimuth, camera.elevation, camera.distance = CAMERAS[args.camera]
        scene_option = mujoco.MjvOption()
        hide_tendons = getattr(args, "hide_tendons", False)
        if hide_tendons:
            scene_option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
        video = Video(args.output / "audience.mp4", 1 / (metrics["control_dt"] * args.stride))
        with np.load(args.episode / "traces.npz") as archive:
            keys = ['integration_state','qpos','qvel','act','state_time','pose_mae']
            if 'external_force' in archive:
                keys += ['external_force','external_point']
            trace = {key:archive[key] for key in keys}
            if trace["integration_state"].shape[1] != mujoco.mj_stateSize(base.model, metrics["state_spec"]):
                raise ValueError("Recorded state size differs from model")
            times = []
            indices = list(range(0, len(trace["state_time"]), args.stride))
            if indices[-1] != len(trace["state_time"]) - 1:
                indices.append(len(trace["state_time"]) - 1)
            for index in indices:
                mujoco.mj_setState(base.model, base.data, trace["integration_state"][index], metrics["state_spec"])
                mujoco.mj_forward(base.model, base.data)
                # This verifies recorded state playback, not resumable task/policy state.
                for field in ("qpos", "qvel", "act"):
                    errors[field] = max(errors[field], float(np.abs(getattr(base.data, field) - trace[field][index]).max()))
                errors["time"] = max(errors["time"], abs(float(base.data.time) - trace["state_time"][index]))
                camera.lookat[:] = base.data.xpos[base.pelvis_id]
                camera.lookat[2] = .95
                renderer.update_scene(base.data, camera=camera, scene_option=scene_option)
                if args.annotate and "external_force" in trace and index < len(trace["external_force"]):
                    for channel, colour in ((0, [.3, .85, 1., 1.]), (1, [1., .65, .15, 1.])):
                        force = trace["external_force"][index, channel]
                        magnitude = np.linalg.norm(force)
                        if magnitude < .05:
                            continue
                        point = trace["external_point"][index, channel]
                        length = min(1.1, .25 + magnitude * .008)
                        g = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(colour, dtype=np.float32))
                        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .025, point - force / magnitude * length, point)
                        renderer.scene.ngeom += 1
                frame = renderer.render()
                if args.annotate:
                    picture = Image.fromarray(frame)
                    draw = ImageDraw.Draw(picture)
                    t = float(base.data.time)
                    draw.rectangle((0, 0, 640, 58), fill=(16, 25, 31))
                    label = f"{metrics['controller_type']} / seed {metrics['seed']}  |  t={t:.2f}s"
                    if variant == "full":
                        label = "Full-body " + label
                    if index:
                        label += f"  |  pose error {trace['pose_mae'][index - 1]:.4f}"
                    draw.text((12, 7), label, font=font, fill=(230, 242, 247))
                    push = metrics.get("perturbation", {})
                    disturbances = metrics.get("disturbances", {}).get("config", {})
                    if disturbances:
                        pulses = pulse_schedule(disturbances)
                        pulse = next((p for p in pulses if p['start_seconds']-1e-8<=t<p['start_seconds']+p['duration_seconds']-1e-8),None)
                        if pulse is None and pulses:
                            pulse = next((p for p in reversed(pulses) if p['start_seconds']<=t),pulses[0])
                        if pulse:
                            start, duration = pulse["start_seconds"], pulse["duration_seconds"]
                            magnitude = np.linalg.norm(pulse["force_world_newtons"])
                            active = start - 1e-8 <= t < start + duration - 1e-8
                            cancelled = metrics.get("disturbances", {}).get("pushes_cancelled_at_seconds")
                            if cancelled is not None and t >= cancelled - 1e-8:
                                active = False
                            text = f"{pulse['location'].replace('_',' ')}: {magnitude:g} N x {duration:g}s = {magnitude*duration:g} N.s"
                            if len(pulses)>1:
                                text = f"{pulses.index(pulse)+1}/{len(pulses)} | " + text
                            if active:
                                text = "PUSH  |  " + text
                        else:
                            active = True
                            text = f"Wind: capped at {disturbances.get('wind',{}).get('max_newtons',0):g} N"
                        draw.text((12, 32), text, font=font, fill=(255, 196, 114) if active else (167, 193, 207))
                    elif push.get("force_y_newtons"):
                        start, duration = push["start_seconds"], push["duration_seconds"]
                        active = start - 1e-8 <= t < start + duration - 1e-8
                        text = f"Sideways pelvis push: {push['force_y_newtons']:g} N at {start:.2f}-{start + duration:.2f}s"
                        if active:
                            text = "PUSH ACTIVE  |  " + text
                        draw.text((12, 32), text, font=font, fill=(255, 196, 114) if active else (167, 193, 207))
                    else:
                        subtitle = "Recorded physical motion / no push"
                        if hide_tendons:
                            subtitle += " / tendons hidden"
                        draw.text((12, 32), subtitle, font=font, fill=(167, 193, 207))
                    if index == len(trace["state_time"]) - 1 and metrics["termination_reason"] == "tracking_failure":
                        draw.rectangle((0, 446, 640, 480), fill=(38, 29, 20))
                        draw.text((12, 453), "Recording stops: pose-tracking limit crossed", font=font, fill=(255, 196, 114))
                    if metrics.get("diagnostic_continuation"):
                        fall = metrics.get("physical_fall")
                        first = metrics.get("first_tracking_failure_seconds")
                        text = "Diagnostic continuation: original pose-error score retained"
                        if first is not None and t >= first - 1e-8:
                            text = f"Tracking limit at {first:.2f}s; continuing physical motion"
                        if fall and t >= fall["time"] - 1e-8:
                            text = f"FALL at {fall['time']:.2f}s | recording impact and aftermath"
                        if metrics.get("invalid_transition") and index == indices[-1]:
                            text = "Simulator stopped: invalid next transition discarded"
                        draw.rectangle((0, 446, 640, 480), fill=(38, 29, 20))
                        draw.text((12, 453), text, font=font, fill=(255, 196, 114))
                    frame = np.asarray(picture)
                video.add(frame)
                times.append(float(base.data.time))
                if len(times) == 1:
                    Image.fromarray(frame).save(args.output / "thumbnail.png")
                fall = metrics.get("physical_fall")
                if fall and base.data.time >= fall["time"] and not (args.output / "fall.png").exists():
                    Image.fromarray(frame).save(args.output / "fall.png")
                if "external_force" in trace and index < len(trace["external_force"]) and np.any(trace["external_force"][index, 1]) and not (args.output / "push.png").exists():
                    Image.fromarray(frame).save(args.output / "push.png")
                if index == indices[-1]:
                    Image.fromarray(frame).save(args.output / "final.png")
            if any(value != 0 for value in errors.values()):
                raise AssertionError(f"Restored state mismatch: {errors}")
    finally:
        if video:
            video.close()
        if renderer:
            renderer.close()
        normalizer.close()
    report = {"created_at": datetime.now(ZONE).isoformat(), "source_episode": str(args.episode.resolve()),
              "body_variant": variant,
              "source_trace_sha256": sha256(args.episode / "traces.npz"), "camera": args.camera,
              "render_stride": args.stride, "frame_period": metrics["control_dt"] * args.stride,
              "includes_final_state": True,
              "quality": args.quality, "shadow_map": shadow, "requested_msaa_samples": samples,
              "annotated": args.annotate,
              "tendons_hidden": hide_tendons,
              "framebuffer": [int(base.model.vis.global_.offwidth), int(base.model.vis.global_.offheight)],
              "frame_times": times, "frames": len(times), "state_max_abs_error": errors,
              "wall_seconds": time.perf_counter() - started, "versions": current["versions"],
              "source_sha256": sha256(Path(__file__)),
              "scope": "recorded state playback; no policy execution, no physics continuation"}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("frame_times", "versions")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=CAMERAS, default="oblique")
    parser.add_argument("--quality", choices=QUALITY, default="inspection")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--annotate", action="store_true", help="Show time, pose error and push timing on the clip")
    parser.add_argument("--hide-tendons", action="store_true", help="Visual inspection option; preserves all recorded physics and muscle controls")
    render(parser.parse_args())
