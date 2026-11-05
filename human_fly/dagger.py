"""Query the teacher on states reached by a mixture of student and teacher actions.

These are training episodes, never pure-student evaluation results. Actions are
selected per control step with a seeded Bernoulli draw, not numerically blended.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
import torch

from human_fly.imitation import Student
from human_fly.observations import CycleFrame
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import load_components, sha256, source_manifest
from human_fly.disturbances import Disturbances, load_config


def query_action(expert, student, observation, rng, probability):
    target, _ = expert.predict(observation, deterministic=True)
    candidate, _ = student.predict(observation, deterministic=True)
    use_teacher = bool(rng.random() < probability)
    return target, candidate, target.copy() if use_teacher else candidate.copy(), use_teacher


def collect(args):
    if os.environ.get("HUMAN_FLY_DEVICE") != "cpu":
        raise ValueError("Use the CPU runtime supervisor")
    if not 0 <= args.expert_probability <= 1 or args.max_steps < 1:
        raise ValueError("Invalid mixture probability or episode length")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate collection seeds")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    body = getattr(args, "body", "legs")
    manifest = source_manifest(body)
    disturbance_config = load_config(getattr(args, "disturbances", None))
    manifest.update({"created_at": datetime.now(ZONE).isoformat(), "mode": "teacher_query",
                     "student_checkpoint": str(args.checkpoint), "student_sha256": sha256(args.checkpoint),
                     "expert_probability": args.expert_probability, "seeds": args.seeds,
                     "cycles_override": args.cycles, "cycle_frame": args.cycle_frame,
                     "torch_threads": torch.get_num_threads(),
                     "disturbances": disturbance_config,
                     "scope": "DAgger-style training collection; not pure-student evaluation"})
    for source in sorted((ROOT / "human_fly").glob("*.py")):
        target = args.output / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    student = Student(args.checkpoint)
    env, normalizer, expert, config = load_components("teacher", False, args.cycles, body)
    if student.policy.config.get("observation_dim", 748) != env.observation_space.shape[0]:
        normalizer.close()
        raise ValueError("Student and teacher body dimensions differ")
    manifest["config"] = config
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    try:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            observation, _ = env.reset(seed=seed)
            base = env.unwrapped
            disturbance = Disturbances(base, disturbance_config, seed) if disturbance_config is not None else None
            frame_transform = CycleFrame(base, args.cycle_frame) if args.cycle_frame is not None else None
            norm_count = float(normalizer.obs_rms.count)
            arrays = defaultdict(list)
            used_teacher = 0
            total_reward = 0.
            started = time.perf_counter()
            reason = "step_limit"
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            def snapshot():
                state = np.empty(mujoco.mj_stateSize(base.model, spec))
                mujoco.mj_getState(base.model, base.data, state, spec)
                arrays["integration_state"].append(state)
                arrays["state_time"].append(float(base.data.time))
                arrays["qpos"].append(base.data.qpos.copy())
            snapshot()
            for _ in range(args.max_steps):
                if disturbance:
                    forces, points, wrenches = disturbance.apply()
                    arrays["external_force"].append(forces)
                    arrays["external_point"].append(points)
                    arrays["external_wrench"].append(wrenches)
                    arrays["external_body_ids"].append(disturbance.body_ids.copy())
                actor_observation = observation
                offset, removed = np.zeros(2), 0
                if frame_transform is not None:
                    actor_observation, offset, removed = frame_transform.transform(observation, base)
                normalized = normalizer.normalize_obs(actor_observation)
                target, candidate, action, chosen = query_action(expert, student, normalized, rng,
                                                                 args.expert_probability)
                for name, value in (("observation", observation), ("policy_observation", normalized),
                                    ("actor_observation", actor_observation), ("observation_translation", offset),
                                    ("expert_action", target), ("student_action", candidate),
                                    ("policy_action", action)):
                    arrays[name].append(value.copy())
                arrays["observation_time"].append(float(base.data.time))
                arrays["teacher_selected"].append(chosen)
                arrays["observation_cycles_removed"].append(removed)
                used_teacher += int(chosen)
                reference = base.qpos_ref.copy()
                previous_time = float(base.data.time)
                observation, reward, terminated, truncated, _ = env.step(action)
                if abs(float(base.data.time) - previous_time - base.dt) > 1e-9 or not np.isfinite(observation).all() or not np.isfinite(reward):
                    raise RuntimeError("Invalid query trajectory: simulator clock jump or non-finite state/reward")
                arrays["applied_action"].append(base.data.ctrl.copy())
                arrays["reward"].append(float(reward))
                total_reward += reward
                snapshot()
                if terminated or truncated:
                    healthy = float(np.abs(base.data.qpos[3:] - reference[3:]).mean()) <= base.qpos_diff_th
                    reason = "horizon" if truncated and healthy else "tracking_failure"
                    break
            if float(normalizer.obs_rms.count) != norm_count:
                raise RuntimeError("Query collection changed teacher normalization")
            episode = args.output / f"seed-{seed}"
            episode.mkdir()
            np.savez_compressed(episode / "traces.npz", **{k: np.asarray(v) for k, v in arrays.items()})
            metrics = {"mode": "teacher_query", "label_controller": "teacher", "kinematic_play": False,
                       "seed": seed, "steps": len(arrays["reward"]), "simulation_seconds": float(base.data.time),
                       "termination_reason": reason, "return": float(total_reward),
                       "expert_probability": args.expert_probability, "teacher_selected_steps": used_teacher,
                       "reference_cycles": base.cycles, "observation_frame_cycle": args.cycle_frame,
                       "wall_seconds": time.perf_counter() - started, "state_spec": int(spec),
                       "normalizer_count_unchanged": True}
            if disturbance:
                metrics["disturbances"] = disturbance.metadata()
            (episode / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            results.append(metrics)
            (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(metrics), flush=True)
    finally:
        normalizer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", choices=("legs", "full"), default="legs")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--expert-probability", type=float, default=.5)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--cycle-frame", type=int)
    parser.add_argument("--disturbances", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args())
