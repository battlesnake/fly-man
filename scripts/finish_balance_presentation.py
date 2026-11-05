"""Resume browser verification and MP4 delivery from the existing verified export."""
import json
from pathlib import Path
import subprocess
import sys
import hashlib


def run(module, *args):
    subprocess.run([sys.executable,"-m",module,*map(str,args)],check=True)


root=Path("artifacts/balance/baseline")
subprocess.run(["node","scripts/check_three_viewer.mjs","artifacts/three-viewer-balance","--balance"],check=True)
for scenario, seed in (("calm",102),("calm",104),("back-jab",102),("back-shove",102),
                       ("shoulder-right-jab",102),("shoulder-left-shove",104),("back-long-shove",102)):
    episode=root/scenario/f"seed-{seed}"
    output=Path(f"artifacts/replays/balance-{scenario}-seed-{seed}")
    if (output/"manifest.json").exists():
        old=json.loads((output/"manifest.json").read_text())
        assert old["source_trace_sha256"]==hashlib.sha256((episode/"traces.npz").read_bytes()).hexdigest()
        continue
    run("human_fly.replay","--episode",episode,"--output",output,"--camera","oblique","--quality","fast","--annotate")
run("human_fly.review","--root",root,"--output","artifacts/balance-review/index.html")
run("human_fly.review")
run("scripts.validate_stage0")
