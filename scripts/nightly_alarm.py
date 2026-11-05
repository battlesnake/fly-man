#!/usr/bin/env python3
"""Queue a scheduled prompt only within the user's Estonia-time work window."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from human_fly.work_window import ZONE, WIND_DOWN, accepts_new_batch, local_clock
THREAD = "01a17219-5921-7ae0-886d-db8d71bba264"
CODEX = "/home/mark/.local/bin/codex"


def permitted(mode: str, now: datetime) -> bool:
    if mode == "start":
        return accepts_new_batch(now)
    if mode == "wrap-up":
        # Late cleanup reminders are still useful; they never authorize compute.
        return WIND_DOWN <= local_clock(now)
    raise ValueError(f"Unknown mode: {mode}")


def command(mode: str, now: datetime) -> list[str]:
    prompt = (ROOT / "ops" / f"nightly-{mode}.txt").read_text()
    timestamp = now.astimezone(ZONE).isoformat()
    message = f"Scheduled project alarm ({timestamp}).\n\n{prompt}"
    return [CODEX, "queue", "--thread", THREAD, "--message", message]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("start", "wrap-up"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    now = datetime.now(ZONE)
    allowed = permitted(args.mode, now)
    print(f"{now.isoformat()} mode={args.mode} permitted={allowed}", flush=True)
    if args.dry_run:
        print(command(args.mode, now)[-1])
        return 0
    if not allowed:
        print("Outside this alarm's work window; no message queued.", flush=True)
        return 0
    result = subprocess.run(command(args.mode, now), cwd=ROOT, timeout=60)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
