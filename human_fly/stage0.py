"""Reproduce the released locomotion teacher and record inspectable episodes."""

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from human_fly.runtime import ROOT, ZONE


ASSETS = Path("/home/mark/tmp/human-fly/sources")
SOURCE = ASSETS / "msgym"
TEACHER = ASSETS / "checkpoints/LocomotionLegs"


def teacher_paths(variant="legs"):
    if variant not in ("legs", "full"):
        raise ValueError("Unknown body variant")
    name = "Legs" if variant == "legs" else "Full"
    return ASSETS / f"checkpoints/Locomotion{name}", f"locomotion{name}.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(variant="legs") -> dict:
    pins = json.loads((ROOT / "configs/assets.json").read_text())
    actual = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    model_root = SOURCE / "msgym/MS-Human-700"
    model_commit = subprocess.check_output(["git", "-C", str(model_root), "rev-parse", "HEAD"], text=True).strip()
    if actual != pins["msgym"]["commit"] or model_commit != pins["msgym"]["model_submodule_commit"]:
        raise RuntimeError("Upstream checkout differs from pinned versions")
    for path in (SOURCE, model_root):
        dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True)
        if dirty.strip():
            raise RuntimeError(f"Tracked upstream files are modified: {path}")
    teacher, configuration = teacher_paths(variant)
    files = {
        "checkpoint": teacher / "checkpoint/best_model.zip",
        "normalization": teacher / "checkpoint/best_env.zip",
        "configuration": teacher / configuration,
        "motion": SOURCE / "msgym/motion_data/walking_gait.npz",
    }
    return {"msgym_commit": actual, "body_commit": model_commit, "body_variant": variant,
            "files": {k: {"path": str(v), "sha256": sha256(v)} for k, v in files.items()},
            "experiment_source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                                          sorted((ROOT / "human_fly").glob("*.py"))},
            "dependency_lock_sha256": sha256(ROOT / "requirements-stage0.lock"),
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "numpy", "mujoco", "gymnasium", "stable-baselines3", "scipy")},
            "python": platform.python_version(), "platform": platform.platform(),
            "device": "cpu", "torch_cuda_build": torch.version.cuda,
            "render_backend": os.environ.get("MUJOCO_GL")}


def load_components(mode: str, render: bool, cycles=None, variant="legs"):
    # Import the actual pinned upstream implementation, including its action map.
    sys.path[:0] = [str(SOURCE / "DynSyn-SAC"), str(SOURCE / "DynSyn-SAC/SB3-Scripts")]
    import msgym  # noqa: F401
    from DynSyn import SAC_DynSyn
    from wrapper.muscle_norm_wrapper import MuscleNormWrapper

    teacher, configuration = teacher_paths(variant)
    config = json.loads((teacher / configuration).read_text())
    expected = "msgym/LocomotionLegsEnv-v1" if variant == "legs" else "msgym/LocomotionFullEnv-v1"
    if config["env_name"] != expected:
        raise RuntimeError("Teacher configuration does not match requested body")
    if cycles is not None:
        if cycles < 1:
            raise ValueError("Positive gait-cycle count required")
        config["single_env_kwargs"]["gait_cycles"] = cycles
    kwargs = dict(config["single_env_kwargs"])
    kwargs["kinematic_play"] = mode == "reference"
    env = gym.make(config["env_name"], **kwargs,
                   render_mode="rgb_array" if render else None, width=640, height=480)
    env = MuscleNormWrapper(env)
    vec = DummyVecEnv([lambda: env])
    normalization = VecNormalize.load(str(teacher / "checkpoint/best_env.zip"), vec)
    normalization.training = False
    normalization.norm_reward = False
    model = None
    if mode == "teacher":
        model = SAC_DynSyn.load(str(teacher / "checkpoint/best_model.zip"), device="cpu")
        if model.observation_space.shape != env.observation_space.shape:
            raise RuntimeError("Teacher observation shape does not match environment")
        if model.action_space.shape != env.action_space.shape:
            raise RuntimeError("Teacher action shape does not match environment")
        model.policy.set_training_mode(False)
    return env, normalization, model, config


class Video:
    def __init__(self, path: Path, fps: float):
        self.process = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x480",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "2", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)

    def add(self, frame):
        if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
            raise ValueError("Unexpected render frame format")
        self.process.stdin.write(frame.tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait(timeout=30) != 0:
            raise RuntimeError("Video encoder failed")


def record_episode(env, normalization, model, mode, seed, out, max_steps, render_stride, stochastic,
                   push_y=0., push_start=1., push_duration=.1, cycle_frame=None,
                   disturbance_config=None, continue_after_failure=False, fall_tail=1.5,
                   aligned_balance=False, observation_adapter=None):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    observation, _ = env.reset(seed=seed)
    base = env.unwrapped
    from human_fly.disturbances import Disturbances, FallMonitor
    disturbance = Disturbances(base, disturbance_config, seed) if disturbance_config is not None else None
    fall_monitor = FallMonitor(base)
    first_failure = None
    invalid_transition = None
    frame_transform = None
    if cycle_frame is not None:
        from human_fly.observations import CycleFrame
        frame_transform = CycleFrame(base, cycle_frame)
    initial_pelvis = base.data.xpos[base.pelvis_id].copy()
    initial_norm_count = float(normalization.obs_rms.count)
    from human_fly.balance import sample_balance
    whole_body = base.model.nu == 700
    aligned_sampler = None
    from human_fly.sensory import append_balance_observation, validate_balance_version
    actor_balance_version = validate_balance_version(getattr(model,'balance_feature_version',None))
    from human_fly.sensory import uses_impact_cue
    from human_fly.impact import ImpactTrace,IMPACT_CUE_VERSION
    impact=ImpactTrace() if uses_impact_cue(actor_balance_version) else None
    if aligned_balance or actor_balance_version:
        if not whole_body:
            raise ValueError('Aligned diagnostics require the full-body model')
        from human_fly.measurements import AlignedBalanceSampler
        aligned_sampler = AlignedBalanceSampler(base)
    from human_fly.sensory import MECHANICAL_READOUT_VERSION
    foot_sampler=None
    if actor_balance_version==MECHANICAL_READOUT_VERSION:
        from human_fly.foot_feedback import FootFeedbackSampler
        foot_sampler=FootFeedbackSampler(base.model)
    arrays = defaultdict(list)
    timings = defaultdict(float)
    telemetry = [{"time": float(base.data.time),
                  "pose_mae": float(np.abs(base.data.qpos[3:] - base.qpos_ref[3:]).mean()),
                  "height": float(initial_pelvis[2]), "distance_x": 0.0,
                  "contacts": int(base.data.ncon), "reward": 0.0,
                  "activation_mean": float(base.data.ctrl.mean()), **fall_monitor.sample()}]
    if whole_body:
        telemetry[0]['balance'] = sample_balance(base)
    if aligned_sampler:
        telemetry[0]['aligned_balance'] = aligned_sampler.sample()
    video = Video(out / "audience.mp4", 1 / (base.dt * render_stride)) if render_stride else None
    started = time.perf_counter()
    reward_sum = 0.0
    reason = "step_limit"
    events = []
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state_size = mujoco.mj_stateSize(base.model, state_spec)

    def snapshot():
        arrays["state_time"].append(float(base.data.time))
        for field in ("qpos", "qvel", "act", "ctrl"):
            arrays[field].append(getattr(base.data, field).copy())
        state = np.empty(state_size, dtype=np.float64)
        mujoco.mj_getState(base.model, base.data, state, state_spec)
        arrays["integration_state"].append(state)
        arrays["pelvis"].append(base.data.xpos[base.pelvis_id].copy())
        arrays["ncon"].append(int(base.data.ncon))

    def render_frame():
        before = time.perf_counter()
        frame = env.render()
        timings["render_seconds"] += time.perf_counter() - before
        before = time.perf_counter()
        video.add(frame)
        timings["encode_write_seconds"] += time.perf_counter() - before
        arrays["video_time"].append(float(base.data.time))
        if len(arrays["video_time"]) == 1:
            from PIL import Image
            Image.fromarray(frame).save(out / "thumbnail.png")

    try:
        snapshot()
        if video:
            render_frame()
        budget = max_steps + (int(np.ceil(fall_tail / base.dt)) if continue_after_failure else 0)
        for step in range(budget):
            if step >= max_steps and fall_monitor.first is None:
                break
            saved_lengths = {key: len(value) for key, value in arrays.items()}
            saved_event_count = len(events)
            previous_time = float(base.data.time)
            if disturbance:
                forces, points, wrenches = disturbance.apply()
                arrays["external_force"].append(forces)
                arrays["external_point"].append(points)
                arrays["external_wrench"].append(wrenches)
                arrays["external_body_ids"].append(disturbance.body_ids.copy())
                active = bool(np.any(forces[1]))
                previous = bool(step and np.any(arrays["external_force"][-2][1]))
                if active != previous:
                    events.append({"event": "push_start" if active else "push_end", "time": float(base.data.time),
                                   "force_world_newtons": forces[1].tolist(), "point_world_metres": points[1].tolist()})
            else:
                force = push_y if push_start <= base.data.time + 1e-9 < push_start + push_duration else 0.
                base.data.xfrc_applied[base.pelvis_id, 1] = force
                arrays["pelvis_external_force"].append(base.data.xfrc_applied[base.pelvis_id].copy())
                if force and (step == 0 or not arrays["pelvis_external_force"][-2][1]):
                    events.append({"event": "lateral_push_start", "time": float(base.data.time), "force_y_newtons": force})
                elif not force and step and arrays["pelvis_external_force"][-2][1]:
                    events.append({"event": "lateral_push_end", "time": float(base.data.time)})
            target = base.qpos_ref.copy()
            arrays["observation_time"].append(float(base.data.time))
            arrays["observation"].append(observation.copy())
            actor_observation = observation
            offset, removed = np.zeros(2), 0
            if observation_adapter is not None:
                if frame_transform is None:raise ValueError('Reference adaptation requires an explicit observation frame')
                actor_observation,offset,removed,condition_target,condition_time=observation_adapter.transform(observation,base,frame_transform)
                arrays['conditioning_reference_target'].append(condition_target)
                arrays['conditioning_reference_time'].append(condition_time)
            elif frame_transform is not None:
                actor_observation, offset, removed = frame_transform.transform(observation, base)
            arrays["actor_observation"].append(actor_observation.copy())
            arrays["observation_translation"].append(offset.copy())
            arrays["observation_cycles_removed"].append(removed)
            policy_observation = normalization.normalize_obs(actor_observation)
            mechanical=None
            if foot_sampler:
                from human_fly.foot_feedback import mechanical_features
                current=telemetry[-1]['aligned_balance']
                foot=foot_sampler.physical(aligned_sampler.data,expected_time=current['time'])
                mechanical=mechanical_features(current,foot)
                arrays['mechanical_feedback'].append(mechanical.copy())
            policy_observation = append_balance_observation(policy_observation,
                telemetry[-1].get('aligned_balance'), actor_balance_version,
                impact_gate=impact.value if impact else None,mechanical_feedback=mechanical)
            if impact:arrays['impact_gate'].append(impact.value)
            arrays["policy_observation"].append(policy_observation.copy())
            arrays["reference_target"].append(target)
            before = time.perf_counter()
            if mode in ("teacher", "student"):
                action, _ = model.predict(policy_observation, deterministic=not stochastic)
            else:
                action = np.zeros(base.model.nu, dtype=np.float32)
            timings["inference_seconds"] += time.perf_counter() - before
            arrays["policy_action"].append(action.copy())
            before = time.perf_counter()
            if mode in ("teacher", "student"):
                observation, reward, terminated, truncated, info = env.step(action)
            else:
                # Bypass the sigmoid: this baseline really has zero muscle control.
                observation, reward, terminated, truncated, info = base.step(action)
            timings["environment_seconds"] += time.perf_counter() - before
            valid_time = abs(float(base.data.time) - previous_time - base.dt) < 1e-9
            if not valid_time or not np.isfinite(observation).all() or not np.isfinite(reward):
                invalid_transition = {"event": "simulation_invalid", "time": previous_time,
                                      "attempted_next_time": previous_time + base.dt,
                                      "observed_time": float(base.data.time),
                                      "reason": "simulator clock reset/jump" if not valid_time else "non-finite state/reward"}
                # Discard only the invalid attempted transition; preserve the valid prefix.
                for key, values in arrays.items():
                    del values[saved_lengths.get(key, 0):]
                del events[saved_event_count:]
                mujoco.mj_setState(base.model, base.data, arrays["integration_state"][-1], state_spec)
                mujoco.mj_forward(base.model, base.data)
                reason = "simulation_invalid"
                events.append(invalid_transition)
                break
            if impact:impact.advance(base.data.xfrc_applied[:,:3],base.dt)
            arrays["applied_action"].append(base.data.ctrl.copy())
            arrays["reward"].append(float(reward))
            for key, value in info.items():
                if key.startswith("reward_"):
                    arrays[key].append(float(value))
            error = float(np.abs(base.data.qpos[3:] - target[3:]).mean())
            arrays["pose_mae"].append(error)
            reward_sum += reward
            snapshot()
            row = {"time": float(base.data.time), "pose_mae": error,
                   "height": float(base.data.xpos[base.pelvis_id, 2]),
                   "distance_x": float(base.data.xpos[base.pelvis_id, 0] - initial_pelvis[0]),
                   "contacts": int(base.data.ncon), "reward": float(reward),
                   "activation_mean": float(base.data.ctrl.mean()), **fall_monitor.sample()}
            telemetry.append(row)
            if whole_body:
                row['balance'] = sample_balance(base)
            if aligned_sampler:
                row['aligned_balance'] = aligned_sampler.sample()
            if fall_monitor.first and not any(e["event"] == "physical_fall" for e in events):
                events.append(fall_monitor.first)
                if disturbance and disturbance.multiple:
                    disturbance.cancelled_at=float(base.data.time)
            if video and (step + 1) % render_stride == 0:
                render_frame()
            if terminated or truncated:
                original_reason = "horizon" if truncated and error <= base.qpos_diff_th else "tracking_failure"
                if original_reason == "tracking_failure" and first_failure is None:
                    first_failure = float(base.data.time)
                    events.append({"event": "tracking_failure", "time": first_failure,
                                   "terminated": bool(terminated), "truncated": bool(truncated)})
                if not continue_after_failure:
                    reason = original_reason
                    break
                if truncated and fall_monitor.first is None:
                    reason = "diagnostic_horizon"
                    break
            if continue_after_failure and fall_monitor.first and base.data.time >= fall_monitor.first["time"] + fall_tail - 1e-9:
                reason = "physical_fall_with_tail"
                break
        if video and arrays["video_time"][-1] != float(base.data.time):
            render_frame()
        if float(normalization.obs_rms.count) != initial_norm_count:
            raise RuntimeError("Evaluation changed the saved normalization statistics")
    finally:
        if video:
            before = time.perf_counter()
            video.close()
            timings["encode_close_seconds"] += time.perf_counter() - before

    elapsed = time.perf_counter() - started
    np.savez_compressed(out / "traces.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    (out / "telemetry.json").write_text(json.dumps(telemetry))
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    metrics = {
        "mode": mode, "seed": seed, "steps": len(arrays["reward"]),
        "external_force_cue_version": IMPACT_CUE_VERSION if impact else None,
        "simulation_seconds": float(base.data.time), "wall_seconds": elapsed,
        "environment_steps_per_second": len(arrays["reward"]) / timings["environment_seconds"],
        "end_to_end_steps_per_second": len(arrays["reward"]) / elapsed,
        "real_time_factor": float(base.data.time) / elapsed,
        "return": float(reward_sum), "termination_reason": reason,
        "mean_pose_mae": float(np.mean(arrays["pose_mae"])),
        "max_pose_mae": float(np.max(arrays["pose_mae"])),
        "pelvis_displacement": (base.data.xpos[base.pelvis_id] - initial_pelvis).tolist(),
        "timings": dict(timings), "action_count": base.model.nu,
        "environment_id": env.spec.id if env.spec else None,
        "model_nq": base.model.nq, "model_nv": base.model.nv,
        "observation_count": int(observation.size), "physics_dt": float(base.model.opt.timestep),
        "control_dt": base.dt, "video_stride": render_stride,
        "video_frame_times": arrays.get("video_time") if video else None,
        "policy_sampling": "stochastic" if stochastic else "deterministic",
        "kinematic_play": mode == "reference", "gravity": base.model.opt.gravity.tolist(),
        "contact_sampling": "control-step snapshots; not substep impact events",
        "aligned_measurement_version": "aligned-centroidal-v1" if aligned_sampler else None,
        "actor_balance_feature_version": actor_balance_version,
        "mechanical_feature_version": 'foot-centroidal-input-v1' if foot_sampler else None,
        "policy_observation_count": int(arrays['policy_observation'][0].size) if arrays['policy_observation'] else None,
        "actor_feature_timing": 'Current pre-action telemetry; contact loads retain last-solver time' if actor_balance_version else None,
        "state_spec": int(state_spec), "state_size": state_size,
        "normalizer_count_unchanged": True,
        "controller_type": getattr(model, "controller_type", mode),
        "student_training_steps": getattr(model, "training_steps", None),
        "training_algorithm": getattr(model, "algorithm", None),
        "readout_silenced": getattr(model, "silence_readout", False),
        "torch_threads": torch.get_num_threads(),
        "timing_scope": "rollout loop including capture, excluding model load and final trace compression",
        "reference_cycles": base.cycles,
        "initial_reference_time_seconds": float(base.init_time),
        "reference_trajectory_index": int(base.current_traj_index),
        "observation_frame_cycle": cycle_frame,
        "diagnostic_continuation": continue_after_failure,
        "first_tracking_failure_seconds": first_failure,
        "physical_fall": fall_monitor.first,
        "invalid_transition": invalid_transition,
        "post_fall_recording_seconds": fall_tail if continue_after_failure else 0.,
        "perturbation": {"force_y_newtons": push_y, "start_seconds": push_start, "duration_seconds": push_duration,
                         "applied_impulse_y_newton_seconds": float(np.asarray(arrays["pelvis_external_force"])[:, 1].sum() * base.dt) if not disturbance else 0.},
    }
    if disturbance:
        metrics["disturbances"] = {**disturbance.metadata(),
                                  "applied_impulse_world_newton_seconds": (np.asarray(arrays["external_force"]).sum(axis=0) * base.dt).tolist(),
                                  "peak_force_newtons": np.linalg.norm(arrays["external_force"], axis=2).max(axis=0).tolist()}
    if whole_body:
        from human_fly.balance import recovery_summary
        metrics['recovery'] = recovery_summary(telemetry, metrics)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("teacher", "zero", "reference", "student"), default="teacher")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--body", choices=("legs", "full"), default="legs")
    parser.add_argument("--silence-readout", action="store_true")
    parser.add_argument("--graph-backend", choices=("full", "compiled"))
    parser.add_argument("--torch-threads", type=int, help="Default: two for students (selected benchmark), one for teacher/baselines")
    parser.add_argument("--cycles", type=int, help="Explicit changed-horizon test; the released task uses three cycles")
    parser.add_argument("--cycle-frame", type=int, help="Experimental observation recentering to this reference cycle; body stays in world coordinates")
    parser.add_argument("--push-y", type=float, default=0., help="External lateral pelvis force in newtons")
    parser.add_argument("--push-start", type=float, default=1.)
    parser.add_argument("--push-duration", type=float, default=.1)
    parser.add_argument("--disturbances", type=Path, help="JSON physical wind and anatomical push configuration")
    parser.add_argument("--continue-after-failure", action="store_true", help="Diagnostic only: keep original failure time, then record recovery/fall")
    parser.add_argument("--fall-tail", type=float, default=1.5, help="Physical seconds to record after a detected fall")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--render-stride", type=int, default=2, help="0 disables rendering")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.torch_threads is None:
        args.torch_threads = 2 if args.mode == "student" else 1
    if args.max_steps < 1 or args.render_stride < 0:
        parser.error("Invalid step count or render stride")
    if not np.isfinite(args.fall_tail) or args.fall_tail < 0 or (args.disturbances and args.push_y):
        parser.error("Invalid fall tail or mixed legacy/configured forces")
    if (args.disturbances or args.continue_after_failure) and args.mode not in ("teacher", "student"):
        parser.error("Disturbed/continued episodes require a physical controller")
    from human_fly.disturbances import load_config
    disturbance_config = load_config(args.disturbances)
    if args.mode == "student" and (args.checkpoint is None or args.stochastic):
        parser.error("Student evaluation requires a checkpoint and deterministic sampling")
    if args.mode != "student" and (args.checkpoint is not None or args.silence_readout):
        parser.error("Checkpoint and readout silencing apply only to students")
    if args.torch_threads < 1:
        parser.error("At least one PyTorch thread required")
    if args.cycles is not None and args.cycles < 1:
        parser.error("Positive cycle count required")
    if args.cycle_frame is not None and (args.cycle_frame < 0 or args.mode not in ("teacher", "student")):
        parser.error("Cycle-frame tests require a nonnegative retained cycle and a physical controller")
    if not all(np.isfinite(x) for x in (args.push_y, args.push_start, args.push_duration)) or args.push_start < 0 or args.push_duration <= 0:
        parser.error("Invalid perturbation settings")
    if args.push_y and args.mode not in ("teacher", "student"):
        parser.error("Perturbations apply only to physical controlled rollouts")
    if os.environ.get("HUMAN_FLY_DEVICE") != "cpu":
        parser.error("Stage 0 is CPU-only; launch through human_fly.runtime")
    torch.set_num_threads(args.torch_threads)
    manifest = source_manifest(args.body)
    args.output.mkdir(parents=True, exist_ok=False)
    for source in [*sorted((ROOT / "human_fly").glob("*.py")),
                   ROOT / "requirements-stage0.lock", ROOT / "configs/assets.json"]:
        target = args.output / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    manifest.update({"created_at": datetime.now(ZONE).isoformat(), "mode": args.mode,
                     "seeds": args.seeds, "stochastic": args.stochastic,
                     "scope": "student imitation evaluation" if args.mode == "student" else "human teacher/baseline reproduction"})
    env, normalization, model, config = load_components(args.mode, bool(args.render_stride), args.cycles, args.body)
    if args.mode == "student":
        from human_fly.imitation import Student
        model = Student(args.checkpoint, silence_readout=args.silence_readout, backend=args.graph_backend)
        student_config = getattr(model.policy, "config", {})
        if student_config.get("observation_dim", 748) != env.observation_space.shape[0] or student_config.get("action_dim", 100) != env.action_space.shape[0]:
            normalization.close()
            raise ValueError("Student checkpoint dimensions do not match the selected body")
        manifest["student"] = {"kind": model.controller_type, "checkpoint": str(args.checkpoint),
                               "sha256": sha256(args.checkpoint), "training_steps": model.training_steps,
                               "readout_silenced": args.silence_readout}
        manifest["student"]["graph_backend"] = getattr(model.policy, "backend", None)
    manifest["config"] = config
    manifest["task_changes"] = {"cycles_override": args.cycles, "push_y_newtons": args.push_y,
                                "push_start_seconds": args.push_start, "push_duration_seconds": args.push_duration,
                                "cycle_frame": args.cycle_frame}
    manifest["task_changes"].update(disturbances=disturbance_config, diagnostic_continuation=args.continue_after_failure,
                                    post_fall_seconds=args.fall_tail)
    manifest["teacher_num_timesteps"] = int(model.num_timesteps) if args.mode == "teacher" else None
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    try:
        for seed in args.seeds:
            metrics = record_episode(env, normalization, model, args.mode, seed,
                                     args.output / f"seed-{seed}", args.max_steps,
                                     args.render_stride, args.stochastic, args.push_y, args.push_start, args.push_duration,
                                     args.cycle_frame, disturbance_config, args.continue_after_failure, args.fall_tail)
            results.append(metrics)
            print(json.dumps({key: metrics[key] for key in
                              ("mode", "seed", "steps", "simulation_seconds",
                               "termination_reason", "return", "real_time_factor")}), flush=True)
            (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        normalization.close()


if __name__ == "__main__":
    main()
