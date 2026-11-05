"""Create the isolated CPU-only reproduction environment; run through runtime."""

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/home/mark/tmp/human-fly/sources/msgym")
VENV = ROOT / ".venv"
os.environ["UV_CACHE_DIR"] = "/home/mark/tmp/human-fly/cache/uv"
os.environ["UV_NO_PROGRESS"] = "1"
os.environ["UV_LINK_MODE"] = "copy"


def run(*command):
    subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    if not (VENV / "bin/python").exists():
        run("uv", "venv", str(VENV), "--python", "/usr/bin/python3")
    run("uv", "pip", "install", "--python", str(VENV / "bin/python"),
        "--index", "https://download.pytorch.org/whl/cpu", "torch==2.10.0")
    requirements = ROOT / "requirements-stage0.lock"
    if not requirements.exists():
        requirements = ROOT / "requirements-stage0.in"
    run("uv", "pip", "install", "--python", str(VENV / "bin/python"),
        "-r", str(requirements))
    run("uv", "pip", "install", "--python", str(VENV / "bin/python"),
        "--no-deps", "-e", str(SOURCE))
