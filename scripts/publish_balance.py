"""Export selected continued diagnostics, annotate full clips, and build their review."""
import json
from pathlib import Path
import subprocess
import sys


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str,args)], check=True)


root = Path("artifacts/balance/baseline")
subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],check=True)
run("scripts.balance_diagnostics", "--checkpoint", "artifacts/imitation/graph-wind-pilot/checkpoint-105000.pt",
    "--output", "artifacts/balance/wind-pilot")
run("scripts.validate_balance", "artifacts/balance/wind-pilot")
rows = json.loads((root/"results.json").read_text())
selection = []
# Show a matched success/fall pair first; retain every diagnostic in the menu.
order = ["back-shove", "back-jab", "shoulder-right-jab", "shoulder-right-shove",
         "shoulder-left-jab", "shoulder-left-shove", "back-long-shove", "chest-backward-jab", "wind", "calm"]
for name in order:
    for m in [r for r in rows if r["scenario"] == name]:
        pulse = m["disturbances"]["config"].get("push")
        info = f"{sum(x*x for x in pulse['force_world_newtons'])**.5:g} N / {pulse['duration_seconds']:g} s" if pulse else "gentle wind" if name=="wind" else "no push; full continuation"
        fall = m["physical_fall"]
        outcome = f"fall at {fall['time']:.2f} s" if fall else "no fall within 12 s"
        selection.append({"path":str(root/name/f"seed-{m['seed']}"),
                          "label":f"{name.replace('-',' ')} · seed {m['seed']}",
                          "reason":f"{info}; {outcome}. Original pose-error score retained separately.",
                          "group":"Full natural falls" if name=="calm" else "Gentle wind" if name=="wind" else "Shoulder pushes" if name.startswith("shoulder") else "Back and chest pushes"})
config = Path("configs/viewer-balance-runs.json")
# Predeclared examples for before/after inspection; all baseline conditions stay visible.
for name, seed in (("wind",102), ("back-jab",102), ("shoulder-right-shove",102), ("calm",102), ("back-long-shove",104)):
    selection.append({"path":f"artifacts/balance/wind-pilot/{name}/seed-{seed}",
                      "label":f"After training · {name.replace('-',' ')} · {seed}",
                      "reason":"105k disturbance-training pilot; compare the same scenario and seed at 100k. Development example, not a fresh test.",
                      "group":"After disturbance training"})
config.write_text(json.dumps(selection,indent=2)+"\n")
subprocess.run(["npm","run","build"],cwd="web/viewer",check=True)
run("human_fly.three_export","--runs",config,"--output","artifacts/three-viewer-balance")
run("scripts.finish_balance_presentation")
