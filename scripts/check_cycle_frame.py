"""Verify recentering changes only the intended observation coordinates, not physics."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from human_fly.observations import CycleFrame
from human_fly.stage0 import load_components


def main():
    torch.set_num_threads(1)
    env, normalizer, _, _ = load_components("zero", False, 10)
    checked = 0
    max_world, max_actor = 0., 0.
    try:
        for seed in range(100, 106):
            env.reset(seed=seed)
            base = env.unwrapped
            transform = CycleFrame(base, 1)
            with np.load(f"artifacts/stage0/teacher-cycle-frame-1/seed-{seed}/traces.npz") as trace:
                for i, observation in enumerate(trace["observation"]):
                    spec = mujoco.mjtState.mjSTATE_INTEGRATION
                    mujoco.mj_setState(base.model, base.data, trace["integration_state"][i], spec)
                    before = np.empty(mujoco.mj_stateSize(base.model, spec))
                    after = np.empty_like(before)
                    mujoco.mj_getState(base.model, base.data, before, spec)
                    transformed, translation, removed = transform.transform(observation, base)
                    mujoco.mj_getState(base.model, base.data, after, spec)
                    assert np.array_equal(before, after)
                    assert np.array_equal(transformed, trace["actor_observation"][i])
                    assert np.array_equal(translation, trace["observation_translation"][i])
                    assert removed == trace["observation_cycles_removed"][i]
                    changed = np.zeros(len(observation), dtype=bool)
                    for name in ("qpos", "qpos_ref"):
                        span = transform.slices[name]
                        changed[[span.start, span.start + 2]] = True
                    span = transform.slices["qpos_ref_future"]
                    for offset in range(span.start, span.stop, base.model.nq):
                        changed[[offset, offset + 2]] = True
                    assert np.array_equal(observation[~changed], transformed[~changed])
                    qpos = transform.slices["qpos"]
                    reference = transform.slices["qpos_ref"]
                    np.testing.assert_allclose(transformed[qpos] - transformed[reference],
                                               observation[qpos] - observation[reference], atol=1e-6, rtol=0)
                    assert np.array_equal(normalizer.normalize_obs(transformed), trace["policy_observation"][i])
                    max_world = max(max_world, float(observation[qpos][2]))
                    max_actor = max(max_actor, float(transformed[qpos][2]))
                    checked += 1
    finally:
        normalizer.close()
    report = {"passed": True, "checked_control_intervals": checked, "max_world_root_x": max_world,
              "max_actor_root_x": max_actor, "physical_integration_state_unchanged": True,
              "unchanged_nontranslation_features": True, "relative_body_reference_error_preserved_atol": 1e-6,
              "saved_normalized_inputs_reproduced_exactly": True}
    output = Path("artifacts/verification/cycle-frame.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
