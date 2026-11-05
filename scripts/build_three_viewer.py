"""Build pinned JavaScript and export the requested recorded runs."""
import subprocess
import sys
from human_fly.runtime import ROOT

subprocess.run(["npm", "run", "build"], cwd=ROOT / "web/viewer", check=True)
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_runtime.py", "-v"], check=True)
subprocess.run([sys.executable, "-m", "human_fly.three_export"], check=True)
