"""Export an interactive, software-canvas inspector for recorded body trajectories."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import load_components, sha256, source_manifest


def export(episodes, output):
    if os.environ.get("HUMAN_FLY_DEVICE") != "cpu":
        raise ValueError("Launch the inspector export with the CPU runtime supervisor")
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    assets = source_manifest()
    env, normalizer, _, _ = load_components("zero", False)
    runs = []
    try:
        base = env.unwrapped
        names = [mujoco.mj_id2name(base.model, mujoco.mjtObj.mjOBJ_BODY, i) or str(i)
                 for i in range(base.model.nbody)]
        parents = base.model.body_parentid.tolist()
        skull_id = mujoco.mj_name2id(base.model, mujoco.mjtObj.mjOBJ_GEOM, "skull")
        if skull_id < 0:
            raise ValueError("Expected skull geometry in this body model")
        skull_radius = float(base.model.geom_rbound[skull_id])
        ghost = mujoco.MjData(base.model)
        for episode in episodes:
            metadata = json.loads((episode / "metrics.json").read_text())
            original = json.loads((episode.parent / "manifest.json").read_text())
            for key in ("body_commit", "msgym_commit"):
                if original[key] != assets[key]:
                    raise ValueError(f"Inspector asset mismatch: {key}")
            if metadata["kinematic_play"]:
                raise ValueError("This inspector compares physical controllers")
            env.reset(seed=metadata["seed"])
            positions, references, skull, reference_skull = [], [], [], []
            with np.load(episode / "traces.npz") as trace:
                for i, state in enumerate(trace["integration_state"]):
                    mujoco.mj_setState(base.model, base.data, state, metadata["state_spec"])
                    mujoco.mj_forward(base.model, base.data)
                    if not np.array_equal(base.data.qpos, trace["qpos"][i]):
                        raise AssertionError("Inspector restoration changed qpos")
                    positions.append(base.data.xpos.copy())
                    skull.append(base.data.geom_xpos[skull_id].copy())
                    # At a resulting state, show the target used for that interval.
                    ghost.qpos[:] = trace["reference_target"][max(0, i - 1)]
                    mujoco.mj_forward(base.model, ghost)
                    references.append(ghost.xpos.copy())
                    reference_skull.append(ghost.geom_xpos[skull_id].copy())
                times = trace["state_time"].tolist()
            if not np.isfinite(positions).all() or not np.isfinite(references).all():
                raise ValueError("Non-finite inspector coordinates")
            runs.append({"name": f"{episode.parent.name} / seed {metadata['seed']}",
                         "source_episode": str(episode.resolve()), "trace_sha256": sha256(episode / "traces.npz"),
                         "metrics": metadata, "times": times,
                         "positions": np.asarray(positions).round(7).tolist(),
                         "references": np.asarray(references).round(7).tolist(),
                         "skull": np.asarray(skull).round(7).tolist(),
                         "reference_skull": np.asarray(reference_skull).round(7).tolist(),
                         "telemetry": json.loads((episode / "telemetry.json").read_text())})
    finally:
        normalizer.close()
    payload = {"names": names, "parents": parents, "pelvis": int(base.pelvis_id), "skull_radius": skull_radius, "runs": runs}
    template = (ROOT / "human_fly/inspector.html").read_text()
    encoded = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    (output / "index.html").write_text(template.replace("__EPISODES__", encoded))
    report = {"created_at": datetime.now(ZONE).isoformat(), "episodes": len(runs),
              "source_hashes": {run["source_episode"]: run["trace_sha256"] for run in runs},
              "vertices_per_frame": len(names), "frames": sum(len(run["times"]) for run in runs),
              "html_bytes": (output / "index.html").stat().st_size,
              "geometry": "body-frame origins joined to parents plus skull bounding-sphere marker; recomputed from recorded qpos, rounded to 1e-7 m",
              "reference_timing": "target of preceding action interval; initial frame shows first action target",
              "scope": "interactive recorded playback, not live simulation or branch/resume",
              "versions": assets["versions"],
              "exporter_sha256": sha256(Path(__file__)), "template_sha256": sha256(ROOT / "human_fly/inspector.html")}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.episodes, args.output)
