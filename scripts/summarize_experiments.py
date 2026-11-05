"""Publish matched validation results without mixing changed tasks or assisted data."""

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = {}
    for path in sorted((ROOT / "artifacts/stage0").glob("*/manifest.json")):
        if not (path.parent / "metrics.json").exists():
            continue
        manifest = json.loads(path.read_text())
        metrics = json.loads((path.parent / "metrics.json").read_text())
        batch = [r for r in metrics if 100 <= r["seed"] < 110]
        if len(batch) != 10 or {r["seed"] for r in batch} != set(range(100, 110)):
            continue
        changes = manifest.get("task_changes", {})
        if changes.get("push_y_newtons", 0) or changes.get("cycles_override") not in (None, 3) or changes.get("cycle_frame") is not None:
            continue
        if manifest.get("mode") not in ("teacher", "student") or manifest.get("stochastic", False):
            continue
        student = manifest.get("student", {})
        if student.get("readout_silenced", False):
            continue
        kind = student.get("kind", "teacher")
        updates = student.get("training_steps", 0)
        mse = None
        checkpoint = student.get("checkpoint")
        if checkpoint:
            result = ROOT / Path(checkpoint).parent / "result.json"
            if result.exists():
                learned = json.loads(result.read_text())
                if learned["steps"] == updates:
                    mse = learned["full_validation"]["action_mse"]
        row = {"run": path.parent.name, "kind": kind, "updates": updates,
               "completed": sum(r["termination_reason"] == "horizon" for r in batch), "episodes": 10,
               "mean_duration_seconds": statistics.mean(r["simulation_seconds"] for r in batch),
               "mean_return": statistics.mean(r["return"] for r in batch), "action_mse": mse,
               "checkpoint": checkpoint, "manifest": str(path.relative_to(ROOT)),
               "created_at": manifest["created_at"]}
        key = (kind, student.get("sha256", "teacher"))
        if key not in rows or row["created_at"] > rows[key]["created_at"]:
            rows[key] = row
    rows = sorted(rows.values(), key=lambda row: ({"teacher": 0, "mlp": 1, "graph": 2}[row["kind"]], row["updates"]))
    if not rows:
        raise ValueError("No complete matched validation batches")
    labels = ["Teacher" if r["kind"] == "teacher" else f"{r['kind'].upper()}\n{r['updates'] // 1000}k" for r in rows]
    colors = [{"teacher": "#aebcc9", "mlp": "#e4b16d", "graph": "#63c8b8"}[r["kind"]] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    x = range(len(rows))
    axes[0].bar(x, [r["completed"] for r in rows], color=colors)
    axes[0].set(ylim=(0, 11), ylabel="Completed / 10", title="Physical reference tracking on the same ten development seeds")
    for i, row in enumerate(rows):
        axes[0].text(i, row["completed"] + .15, str(row["completed"]), ha="center", fontsize=10)
    axes[1].bar(x, [r["mean_duration_seconds"] for r in rows], color=colors)
    axes[1].axhline(3.52, color="#667788", linestyle="--", linewidth=1)
    axes[1].set(ylim=(0, 3.9), ylabel="Mean episode duration (s)", xticks=list(x), xticklabels=labels)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
    output = ROOT / "artifacts/review"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "learning-progress.png", dpi=150)
    plt.close(fig)
    report = {"scope": "development seeds 100–109, original three-cycle physical tracking task, deterministic pure policies",
              "deduplication": "latest evaluation for each identical checkpoint; excludes silencing and changed tasks",
              "rows": rows}
    (output / "learning-progress.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Measured walking experiments", "", "Generated from recorded evaluation artifacts. These are ten development/validation",
             "seeds (100–109), not an untouched final test set. Every row uses the original",
             "three-cycle physical task, the frozen teacher normalizer, deterministic",
             "actions, and no teacher assistance during evaluation. Updates are optimizer",
             "updates; architectures, minibatches, training data and compute differ.", "",
             "| Controller | Updates | Completed | Mean duration | Action MSE | Evidence |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for row in rows:
        error = f"{row['action_mse']:.5f}" if row["action_mse"] is not None else "—"
        lines.append(f"| {row['kind']} | {row['updates']:,} | {row['completed']}/10 | {row['mean_duration_seconds']:.2f} s | {error} | [manifest](../{row['manifest']}) |")
    lines += ["", "![Walking validation progress](../artifacts/review/learning-progress.png)", "",
              "Completion means reaching the 3.52-second reference horizon without crossing",
              "the original joint-tracking threshold. It does not establish disturbance",
              "recovery, free navigation, running, visual perception or full-body gestures.",
              "Action MSE is measured on saved teacher validation states; it is distinct from",
              "closed-loop performance. Missing MSE means no matching full-validation report",
              "was saved for that checkpoint. The teacher and MLP are controls, not fly policies.", "",
              "See [progress](progress.md), [video review](../artifacts/review/index.html), and",
              "the [graph architecture](graph-pilot.md) for context and limitations.", ""]
    candidate = ROOT / "artifacts/evaluation/walking-candidate-100k/results.json"
    if candidate.exists():
        lines += ["## Frozen candidate evaluation", "",
                  "The 100,000-update graph was selected using development results before",
                  "opening seeds 1000–1019. These fresh seeds sample the same motion/body",
                  "reset distribution; this is not a test on new skills or anatomy.", "",
                  "| Condition | Controller | Completed | Mean duration | Evidence |",
                  "| --- | --- | ---: | ---: | --- |"]
        for row in json.loads(candidate.read_text()):
            lines.append(f"| {row['condition']} | {row['controller']} | {row['completed']}/{row['episodes']} | {row['mean_duration_seconds']:.2f} s | [metrics](../{row['output']}/metrics.json) |")
        lines += ["", "All candidate conditions use observation cycle-frame 1, unchanged world",
                  "physics and the original tracking threshold. `test-long` is ten cycles",
                  "(11.70 s); `dev-endurance` is thirty cycles (35.12 s at this control timestep); `dev-push` is ten",
                  "cycles with a 20 N lateral pelvis force for 0.10 s at time 1 s.",
                  "The two development stress tests use seeds 100–105. See the",
                  "[predeclared protocol](../artifacts/evaluation/walking-candidate-100k/protocol.json).",
                  "No subsequent candidate selection used these fresh-seed results tonight.", ""]
    (ROOT / "docs/experiment-results.md").write_text("\n".join(lines))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
