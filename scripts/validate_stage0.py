"""Check actual artifacts: timing, action mapping, and rendering independence."""

import json
import hashlib
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    for seed in (0, 1, 2, 5):
        rendered = "teacher-failure" if seed == 5 else "teacher-rendered"
        with np.load(ROOT / f"artifacts/stage0/{rendered}/seed-{seed}/traces.npz") as a, \
                np.load(ROOT / f"artifacts/stage0/teacher-headless/seed-{seed}/traces.npz") as b:
            for key in ("observation", "policy_observation", "policy_action", "applied_action",
                        "qpos", "qvel", "act", "reward", "integration_state"):
                if not np.array_equal(a[key], b[key]):
                    raise AssertionError(f"Rendered trajectory differs: seed {seed}, {key}")
            checks.append(f"seed {seed}: rendering leaves observations, actions and physics bit-identical")
    for path in sorted((ROOT / "artifacts/stage0").glob("*/seed-*/metrics.json")):
        metrics = json.loads(path.read_text())
        with np.load(path.parent / "traces.npz") as trace:
            steps = metrics["steps"]
            assert len(trace["observation"]) == steps
            assert len(trace["policy_action"]) == steps
            assert len(trace["qpos"]) == steps + 1
            assert np.array_equal(trace["observation_time"], trace["state_time"][:-1])
            assert np.allclose(np.diff(trace["state_time"]), metrics["control_dt"], rtol=0, atol=1e-12)
            assert np.array_equal(trace["ctrl"][1:], trace["applied_action"])
            error = np.abs(trace["qpos"][1:, 3:] - trace["reference_target"][:, 3:]).mean(axis=1)
            assert np.allclose(error, trace["pose_mae"], rtol=0, atol=1e-12)
            if "pelvis_external_force" in trace:
                p = metrics["perturbation"]
                t = trace["observation_time"] + 1e-9
                expected = np.where((t >= p["start_seconds"]) & (t < p["start_seconds"] + p["duration_seconds"]), p["force_y_newtons"], 0)
                assert np.array_equal(expected, trace["pelvis_external_force"][:, 1])
                assert np.isclose(expected.sum() * metrics["control_dt"], p["applied_impulse_y_newton_seconds"])
            if metrics["mode"] in ("teacher", "student"):
                expected = 1 / (1 + np.exp(-5 * (trace["policy_action"] - .5)))
                assert np.allclose(expected, trace["applied_action"], rtol=0, atol=1e-7)
                assert metrics["gravity"] == [0, 0, -9.81]
            video = path.parent / "audience.mp4"
            if video.exists():
                probe = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                    "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(video),
                ], text=True))["streams"][0]
                assert (probe["width"], probe["height"]) == (640, 480)
                assert int(probe["nb_read_frames"]) == len(trace["video_time"])
            checks.append(f"{path.parent.relative_to(ROOT)}: timing, actions, state and video alignment valid")
    for path in sorted((ROOT / "artifacts/replays").glob("*/manifest.json")):
        metadata = json.loads(path.read_text())
        source = Path(metadata["source_episode"]) / "traces.npz"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == metadata["source_trace_sha256"]
        with np.load(source) as trace:
            expected = trace["state_time"][::metadata["render_stride"]]
            if metadata.get("includes_final_state") and expected[-1] != trace["state_time"][-1]:
                expected = np.append(expected, trace["state_time"][-1])
            assert np.array_equal(expected, metadata["frame_times"])
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(path.parent / "audience.mp4"),
        ], text=True))["streams"][0]
        assert int(probe["nb_read_frames"]) == metadata["frames"]
        assert (probe["width"], probe["height"]) == (640, 480)
        assert all(value == 0 for value in metadata["state_max_abs_error"].values())
        checks.append(f"{path.parent.relative_to(ROOT)}: replay hash, states, frames and timestamps valid")
    output = ROOT / "artifacts/stage0/validation.json"
    output.write_text(json.dumps({"passed": True, "checks": checks}, indent=2) + "\n")
    print(f"Passed {len(checks)} recorded-episode checks; results in {output}")


if __name__ == "__main__":
    main()
