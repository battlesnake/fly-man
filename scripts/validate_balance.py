"""Verify saved physical forces, matched starts, fall tails and original scores."""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from human_fly.stage0 import load_components
from human_fly.disturbances import pulse_schedule


root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/balance/baseline")
first_manifest = next(root.glob('*/manifest.json'))
variant = json.loads(first_manifest.read_text()).get('body_variant','legs')
env, norm, _, _ = load_components("zero", False, 30, variant)
base = env.unwrapped
checks = []
try:
    for file in sorted(root.glob("*/seed-*/metrics.json")):
        m = json.loads(file.read_text())
        with np.load(file.parent / "traces.npz") as archive:
            # NPZ indexing decompresses a whole array on every access. Cache the
            # verified fields once, rather than reloading integration states per frame.
            t = {key:archive[key] for key in ('qpos','qvel','act','policy_action',
                 'state_time','pose_mae','reference_target','external_force',
                 'observation_time','integration_state','external_wrench')}
            ids=archive['external_body_ids'] if 'external_body_ids' in archive else None
            assert len(t["qpos"]) == m["steps"] + 1
            np.testing.assert_allclose(np.diff(t["state_time"]), .02, atol=1e-12)
            np.testing.assert_allclose(t["pose_mae"], np.abs(t["qpos"][1:,3:]-t["reference_target"][:,3:]).mean(axis=1), atol=1e-12)
            crossed = np.flatnonzero(t["pose_mae"] > .06)
            first = float(t["state_time"][crossed[0]+1]) if len(crossed) else None
            assert m["first_tracking_failure_seconds"] == first
            d = m["disturbances"]
            impulse = t["external_force"].sum(axis=0) * .02
            np.testing.assert_allclose(impulse, d["applied_impulse_world_newton_seconds"], atol=1e-12)
            wind = d["config"].get("wind", {})
            assert np.max(np.linalg.norm(t["external_force"][:,0], axis=1)) <= wind.get("max_newtons",0) + 1e-12
            expected = np.zeros((m["steps"],3))
            for pulse in pulse_schedule(d['config']):
                active = (t["observation_time"]+1e-9 >= pulse["start_seconds"]) & (t["observation_time"]+1e-9 < pulse["start_seconds"]+pulse["duration_seconds"])
                if d.get('pushes_cancelled_at_seconds') is not None:
                    active &= t['observation_time']<d['pushes_cancelled_at_seconds']-1e-9
                expected[active] = pulse["force_world_newtons"]
            np.testing.assert_array_equal(t["external_force"][:,1], expected)
            for i in range(m["steps"]):
                # Post-step integration states retain the wrench used for that interval.
                mujoco.mj_setState(base.model, base.data, t["integration_state"][i+1], m["state_spec"])
                applied = np.zeros_like(base.data.xfrc_applied)
                for bid, wrench in zip(ids[i] if ids is not None else d["body_ids"], t["external_wrench"][i]):
                    applied[bid] += wrench
                np.testing.assert_array_equal(base.data.xfrc_applied, applied)
            fall = m["physical_fall"]
            if m.get("invalid_transition"):
                assert m["termination_reason"] == "simulation_invalid"
                assert m["invalid_transition"]["time"] == t["state_time"][-1]
                rejected = root.parent / (root.name + "-clock-reset-rejected") / file.parent.relative_to(root) / "traces.npz"
                if rejected.exists():
                    with np.load(rejected) as old:
                        for key in ("qpos", "qvel", "act", "policy_action", "pose_mae"):
                            np.testing.assert_array_equal(t[key], old[key][:len(t[key])])
            if fall and not m.get("invalid_transition"):
                assert m["simulation_seconds"]-fall["time"] >= 1.5-1e-9
                row = json.loads((file.parent/"telemetry.json").read_text())[round(fall["time"]/.02)]
                assert row["fall_ground_contacts"] or (row["height"] < .55 and row["trunk_upright_cosine"] < .5)
            with np.load(root / f"calm/seed-{m['seed']}/traces.npz") as calm:
                np.testing.assert_array_equal(t["qpos"][0], calm["qpos"][0])
                np.testing.assert_array_equal(t["qvel"][0], calm["qvel"][0])
            checks.append({"episode":str(file.parent), "verified":True, "steps":m["steps"], "fall":fall,
                           "invalid_transition":m.get("invalid_transition")})
finally:
    norm.close()
report = {"episodes":len(checks), "checks":checks, "total_body_mass_kg":float(base.model.body_mass.sum()),
          "verified":"force timing, applied state wrenches, matched starts, original scores, and 1.5 s fall aftermath or an explicitly marked simulator-invalid stop"}
(root/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="checks"}),flush=True)
