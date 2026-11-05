"""Build and verify the completed balance video index."""
import subprocess
import sys

for arguments in (["human_fly.review","--root","artifacts/balance/baseline","--output","artifacts/balance-review/index.html"],
                  ["human_fly.review"], ["scripts.validate_stage0"]):
    subprocess.run([sys.executable,"-m",*arguments],check=True)
subprocess.run(["node","scripts/check_review.mjs","artifacts/inspector-walking-candidate", "artifacts/balance-review/index.html"],check=True)
