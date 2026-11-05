"""One bounded completion alarm for the already authorized prefix-learning run.

This queues a review request in the existing conversation. It never launches
training or grants permission, and a changed pause marker cancels the alarm.
"""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from scripts.nightly_alarm import CODEX, ROOT, THREAD

RUN = ROOT / "artifacts/recovery/prefix-stability-20261103"
ALLOWED_RUNS = (RUN, ROOT / "artifacts/recovery/prefix-long-credit-20261103",
                ROOT / "artifacts/recovery/prefix-wide-batch-20261104", ROOT / "artifacts/recovery/prefix-coordinate-20261104",
                ROOT / "artifacts/recovery/prefix-coordinate-temporal-20261104")
PAUSE = ROOT / "ops/work-paused.md"
ZONE = ZoneInfo("Europe/Tallinn")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_outcome(path):
    """An absent result is not completion; report a bound supervisor's early exit."""
    if path is None or not path.exists():
        return None
    rows=[]
    lines=path.read_text().splitlines()
    for i,line in enumerate(lines):
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i!=len(lines)-1:return 'runtime-log-unreadable'
    if not rows:return None
    if rows[0].get('event')!='start':return 'runtime-log-unreadable'
    if any(row.get('event')=='finish' for row in rows):return 'training-supervision-ended'
    start=rows[0]
    if 'supervisor_pid' in start and 'supervisor_start_ticks' in start:
        try:
            actual=Path(f"/proc/{int(start['supervisor_pid'])}/stat").read_text().rsplit(')',1)[1].split()
        except FileNotFoundError:return 'runtime-supervisor-exited'
        if actual[0]=='Z' or actual[19]!=str(start['supervisor_start_ticks']):return 'runtime-supervisor-exited'
    return None


def outcome(now, deadline, run=RUN, training=None, runtime_record=None):
    training = training or run / "training"
    if (run / "pipeline-complete.json").exists():
        return "review-already-completed"
    if (training / "failure.json").exists():
        return "training-failed"
    if (training / "result.json").exists():
        return "training-segment-finished"
    runtime_reason=runtime_outcome(runtime_record)
    if runtime_reason:return runtime_reason
    if now >= deadline:
        return "review-deadline"
    return None


def message(reason, now, training=RUN / "training"):
    pilot = training.parent
    long_credit = pilot.name == 'prefix-long-credit-20261103'
    spec = 'ops/prefix-long-credit-learning-20261103.md' if long_credit else 'ops/recovery-prefix-learning-20261103.md'
    label = 'Longer recovery credit' if long_credit else 'Recovery-state curriculum'
    qualification = '512-to-768'
    if pilot.name == 'prefix-wide-batch-20261104':
        spec = 'ops/wide-actor-batch-learning-20261104.md'
        label = 'Larger actor minibatches'
        qualification = '3072-to-4096'
    if pilot.name == 'prefix-coordinate-20261104':
        spec = 'ops/coordinate-recovery-learning-20261104.md'
        label = 'Eight coordinated corrections'
        qualification = '3072-to-4096 native-only eight-coordinate'
    if pilot.name == 'prefix-coordinate-temporal-20261104':
        spec = 'ops/coordinate-temporal-learning-20261104.md'
        label = 'Persistent coordinated exploration'
        qualification = '3072-to-4096 native conditional eight-coordinate, critic-history and raw-likelihood'
    return f"""Scheduled completion review ({now.isoformat()}; {reason}).

Review the already authorized Human Fly recovery-prefix experiment in
/home/mark/claude/human-fly. This alarm adds no permission. Respect any later user
stop/gaming pause and check current local time, ops/work-paused.md, latest user
messages, docs/progress.md and ops/next-review-request.md before doing work.
Check active continuations and owned scopes first; never duplicate training.

The bounded CPU recovery-prefix job targets one fixed 262,144
optimized-decision endpoint under {pilot.relative_to(ROOT)}.
This alarm monitors segment {training.relative_to(ROOT)}.
Read {spec}. The initialization and method-specific actual
{qualification} optimizer/RNG/counter qualifications passed; do not repeat them.
Check result.json/failure.json and the runtime console for actual completion.
Do not select an intermediate, resume a failed actor, or assume completion.
An ordinary deadline may be continued only to the same declared endpoint with
optimizer/RNG restoration and fresh physical episodes under a new bounded job.

For a complete endpoint, use scripts.finish_stability_learning with --training
{training.relative_to(ROOT)} (or the actual completed
segment), --slug {pilot.name} and --label '{label}'.
Run physical review in aira confine under a bounded CPU supervisor. If its initial,
expanded and nearby-state gates all pass, the declaration additionally requires
30-second calm/back-shove checks against the completed endurance diagnostic.
Those extra gates must pass before qualification/promotion. Preserve untouched
final tests and both retained checkpoint pins. Inspect actual replays and falls.
The conditional scripts.check_prefix_endurance --training <completed segment>
helper is prepared, with five decision tests against saved reference results.
It has not run actual candidate physics yet; use it only after the shared gates
pass and inspect/fix any engineering issue without relaxing the declared gates.

The user's observations about 111/114 were confirmed: 111 falls 8.10 seconds
after its shove ends, and both toe clearance and sustained balance matter.
Completed 30-second diagnostics and nine-run browser viewer are already saved;
do not rerun them. Continue research and measured iteration if this hypothesis
fails, respecting any later pause and existing resource limits. No sub-agents.
Record results and next steps in progress.md, and report honestly in this chat.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--pause-sha256", required=True)
    parser.add_argument("--training", type=Path, default=RUN / "training")
    parser.add_argument("--alarm-name", default="review-alarm")
    parser.add_argument("--runtime-record", type=Path, help="Explicit runtime log bound to this segment; early stops wake review")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    training = args.training.resolve()
    pilot = training.parent
    runtime_record=args.runtime_record.resolve() if args.runtime_record else None
    if runtime_record is not None and (runtime_record.parent != ROOT/'artifacts/runtime' or not runtime_record.is_file()):
        parser.error("Runtime record must already exist in this project's runtime directory")
    if pilot not in ALLOWED_RUNS or not training.name.startswith("training"):
        parser.error("Alarm is restricted to this declared pilot's training segments")
    if not args.alarm_name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in args.alarm_name):
        parser.error("Invalid alarm result name")
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        parser.error("The deadline must include its UTC offset")
    now = datetime.now(ZONE)
    if not 0 < (deadline - now).total_seconds() <= 7200:
        parser.error("Alarm deadline must be within the next two hours")
    if args.dry_run:
        print(json.dumps({"command": [CODEX, "queue", "--resume", "--thread", THREAD],
                          "deadline": deadline.isoformat(),
                          "pause_matches": digest(PAUSE) == args.pause_sha256,
                          "runtime_record":str(runtime_record) if runtime_record else None,
                          "current_outcome": outcome(now, deadline, run=pilot, training=training, runtime_record=runtime_record),
                          "message": message("dry-run", now, training)}, indent=2))
        return
    with (pilot / (args.alarm_name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result_path = pilot / (args.alarm_name + "-result.json")
        if result_path.exists():
            return
        while True:
            now = datetime.now(ZONE)
            reason = "pause-marker-changed" if digest(PAUSE) != args.pause_sha256 else outcome(now, deadline, run=pilot, training=training, runtime_record=runtime_record)
            if reason:
                break
            time.sleep(20)
        result = {"time": now.isoformat(), "reason": reason, "queued": False, "runtime_record":str(runtime_record) if runtime_record else None}
        if reason not in ("pause-marker-changed", "review-already-completed"):
            command = [CODEX, "queue", "--resume", "--thread", THREAD,
                       "--message", message(reason, now, training)]
            try:
                completed = subprocess.run(command, cwd=ROOT, timeout=60,
                                           capture_output=True, text=True)
                result.update(returncode=completed.returncode,
                              stdout=completed.stdout, stderr=completed.stderr,
                              queued=completed.returncode == 0)
            except subprocess.TimeoutExpired:
                result["error"] = "Queue command timed out; delivery unknown; no automatic retry."
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
