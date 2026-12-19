"""Time-bounded experiment supervision inside an AIRA scope.

GPU telemetry is a fail-closed watchdog, not a hardware memory partition. GPU
workloads must additionally bound their framework allocations below the budget.
"""

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from human_fly.work_window import ZONE, accepts_new_batch, compute_deadline, in_night_window


GPU_UUID = "GPU-58e99e8c-f892-8258-5790-b3c9d5493538"
VRAM_STOP_BYTES = 7_000_000_000
VRAM_MAX_BYTES = 8_000_000_000
DAY_VRAM_STOP_BYTES = 9_000_000_000
DAY_VRAM_MAX_BYTES = 10_000_000_000
PACED_MODULES = {'human_fly.ppo', 'human_fly.imitation', 'scripts.train_bc', 'scripts.check_paced_cuda', 'scripts.check_paced_warp',
                 'scripts.probe_warp_batch', 'scripts.check_vector_gpu', 'scripts.check_impact_gpu', 'human_fly.vector_ppo',
                 'scripts.check_vector_terminals', 'scripts.smoke_vector_terminals', 'scripts.run_vector_terminal_pilot',
                 'scripts.qualify_correlated_ppo', 'scripts.qualify_readout_ppo',
                 'scripts.check_training_collapse', 'scripts.smoke_collapse_ppo', 'scripts.qualify_collapse_ppo',
                 'scripts.gpu_dapg', 'scripts.gpu_synergy_dapg', 'scripts.gpu_warp_cem',
                 'scripts.pretrain_mocap_skill_basis', 'scripts.gpu_latent_skill_ppo'}
ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/home/mark/tmp/human-fly/tmp")


def seconds_available(now: datetime, requested: float, restrict_window: bool = True) -> float:
    if now.tzinfo is None or not math.isfinite(requested) or requested <= 0:
        raise ValueError("An aware time and positive timeout are required")
    if not restrict_window:
        return requested
    local = now.astimezone(ZONE)
    if not accepts_new_batch(local):
        raise ValueError("New overnight work is allowed only during 00:30–08:15 Europe/Tallinn")
    deadline = compute_deadline(local)
    remaining = (deadline.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds()
    return min(requested, remaining - 10)


def gpu_budget(now, paced=False):
    return (DAY_VRAM_STOP_BYTES, DAY_VRAM_MAX_BYTES) if paced and not in_night_window(now) else (VRAM_STOP_BYTES, VRAM_MAX_BYTES)


def require_paced_entrypoint(command):
    # Only the instrumented direct entry points may use the daytime exception.
    # A new GPU worker needs pacing integration/verification before adding it.
    if '-m' not in command or command.index('-m')+1 >= len(command) or command[command.index('-m')+1] not in PACED_MODULES:
        raise ValueError('Daytime GPU mode requires a verified, paced Python module entry point')


def pacing_settings(args):
    pause_ms = getattr(args, 'gpu_pause_ms', 10.)
    work_ms = getattr(args, 'gpu_work_ms', 5.)
    if not math.isfinite(pause_ms) or not 1. <= pause_ms <= 1000.:
        raise ValueError('GPU pause must be between 1 and 1000 milliseconds')
    if not math.isfinite(work_ms) or not 0 < work_ms <= 20.:
        raise ValueError('GPU work target must be positive and at most 20 milliseconds')
    if not getattr(args, 'gpu_daytime', False):
        if pause_ms != 10. or work_ms != 5.:
            raise ValueError('Custom GPU pacing requires --gpu-daytime')
        return None
    return {'work_seconds':work_ms/1000., 'sleep_seconds':pause_ms/1000.,
            'synchronize_before_sleep':True}


def own_cgroup() -> Path:
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0" and not controllers and "aira.slice" in path:
            return Path("/sys/fs/cgroup") / path.lstrip("/")
    raise RuntimeError("Launch experiments with aira confine; no AIRA cgroup found")


def cgroup_pids(cgroup: Path) -> set[int]:
    result = set()
    for path in [cgroup / "cgroup.procs", *cgroup.glob("**/cgroup.procs")]:
        try:
            result.update(int(x) for x in path.read_text().split())
        except FileNotFoundError:
            continue
    return result


def project_vram(xml: str, pids: set[int], allowed_uuid: str = GPU_UUID,
                 conservative_device: bool = False) -> int:
    """Count graphics AND compute entries, without double-counting a PID."""
    root = ET.fromstring(xml)
    if not any(g.findtext("uuid") == allowed_uuid for g in root.findall("gpu")):
        raise RuntimeError("Authorized RTX 5080 is absent from telemetry")
    allocations = {}
    unknown = []
    device_used = None
    for gpu in root.findall("gpu"):
        uuid = gpu.findtext("uuid")
        if uuid == allowed_uuid and conservative_device:
            total = gpu.findtext("fb_memory_usage/total", "").split()
            free = gpu.findtext("fb_memory_usage/free", "").split()
            if len(total) != 2 or total[1] != "MiB" or len(free) != 2 or free[1] != "MiB":
                raise RuntimeError("Whole-device GPU usage is unavailable")
            # total-free also includes driver-reserved memory/context overhead.
            device_used = (int(total[0])-int(free[0])) * 1024 * 1024
            if device_used < 0:
                raise RuntimeError("Invalid whole-device GPU memory counters")
        processes = gpu.find("processes")
        if processes is None:
            raise RuntimeError("GPU process telemetry is unavailable")
        for process in processes.findall("process_info"):
            pid = int(process.findtext("pid", "-1"))
            if pid not in pids:
                continue
            if uuid != allowed_uuid:
                raise RuntimeError("Project process used an unauthorized GPU")
            memory = process.findtext("used_memory", "").split()
            if len(memory) != 2 or memory[1] != "MiB":
                unknown.append((pid, process.findtext("used_memory", "")))
                continue
            value = int(memory[0]) * 1024 * 1024
            allocations[pid] = max(value, allocations.get(pid, 0))
    if unknown and not conservative_device:
        raise RuntimeError(f"Unknown GPU memory for project processes: {unknown!r}")
    # Whole-device used VRAM is a conservative upper bound on ALL project jobs,
    # even if per-process memory is unavailable or a worker escaped its scope.
    # Unrelated usage may stop our GPU job early; never stop unrelated processes.
    return max(sum(allocations.values()), device_used or 0)


def single_device_vram(csv_output: str, allowed_uuid: str = GPU_UUID) -> int:
    """Whole-device bound, valid only with exactly the authorized GPU present.

    Querying all XML fields also probes unrelated driver features, which can
    stall under training. The selective memory query includes every allocation
    (graphics, compute, other scopes and driver overhead) through total-free.
    Reject additional/missing devices rather than lose the other-GPU check.
    """
    rows = list(csv.reader(csv_output.strip().splitlines()))
    if len(rows) != 1 or len(rows[0]) != 3 or rows[0][0].strip() != allowed_uuid:
        raise RuntimeError('Expected exactly the authorized RTX 5080 in GPU inventory')
    try:
        total, free = (int(value.strip()) for value in rows[0][1:])
    except ValueError as error:
        raise RuntimeError('Whole-device GPU memory counters unavailable') from error
    if total <= 0 or not 0 <= free <= total:
        raise RuntimeError('Invalid whole-device GPU memory counters')
    return (total-free)*1024*1024


def read_vram(cgroup: Path, conservative_device: bool = False) -> int:
    if conservative_device:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=uuid,memory.total,memory.free',
             '--format=csv,noheader,nounits'], capture_output=True, text=True,
            check=True, timeout=3,
        )
        return single_device_vram(result.stdout)
    result = subprocess.run(
        ["nvidia-smi", "-q", "-x"], capture_output=True, text=True,
        check=True, timeout=3,
    )
    return project_vram(result.stdout, cgroup_pids(cgroup), conservative_device=conservative_device)


def stop_group(proc: subprocess.Popen) -> None:
    # Signal the owned process group even if its original leader has exited.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    until = time.monotonic() + 2
    while time.monotonic() < until:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        # A process blocked in the GPU driver ignores SIGKILL until the call
        # returns; report rather than crash before the finish record.
        print('stop_group: process still exiting after SIGKILL', flush=True)


def run(args: argparse.Namespace) -> int:
    paced = getattr(args, 'gpu_daytime', False)
    pacing = pacing_settings(args)
    if paced:
        require_paced_entrypoint(args.command)
        if args.seconds > 1800:
            raise ValueError('Daytime GPU jobs are limited to 30 minutes per supervised job')
    day_trial = getattr(args, 'gpu_day_trial', False)
    if day_trial:
        # Owner-authorised daytime trial (27 Nov 2026, after BIOS changes): unpaced, night VRAM budget, outside the window.
        # Needs today's date stamp in the environment so a stale launcher cannot reuse it, and stays at 30 minutes per job.
        if args.gpu or paced:
            raise ValueError('--gpu-day-trial replaces --gpu and --gpu-daytime')
        if os.environ.get('HF_DAY_GPU_TRIAL') != datetime.now(ZONE).strftime('%Y-%m-%d'):
            raise ValueError('--gpu-day-trial needs HF_DAY_GPU_TRIAL=<today, YYYY-MM-DD> in the environment (owner authorisation)')
        if args.seconds > 1800:
            raise ValueError('Daytime GPU trial jobs are limited to 30 minutes per supervised job')
    gpu = args.gpu or paced or day_trial
    telemetry = getattr(args, 'gpu_telemetry', 'cli')
    if telemetry not in ('cli','nvml','inproc') or (telemetry == 'nvml' and not args.gpu):
        raise ValueError('NVML telemetry is currently an explicit night-only GPU path')
    if telemetry == 'inproc' and not gpu:
        raise ValueError('In-process heartbeat telemetry requires a GPU mode')
    heartbeat = dict(path=None, seen=False)
    # 9 Nov: a 5 s limit tripped once on a multi-second WSL driver stall of the
    # job itself (it could not be killed for >5 s either). The job's own
    # allocator cap (HUMAN_FLY_TORCH_LIMIT_BYTES) bounds growth meanwhile.
    HEARTBEAT_STALE_SECONDS = 20.
    nvml_reader = None
    selective_cpu = getattr(args, 'verify_cpu_selective', False)
    verify_cpu = args.verify_cpu or selective_cpu
    def read_usage(cgroup):
        if heartbeat['path'] is not None and (heartbeat['seen'] or heartbeat['path'].exists()):
            # Once the job publishes, supervisor-side nvidia-smi is never called again:
            # it blocks in the WSL driver while the job keeps the GPU busy.
            value = json.loads(heartbeat['path'].read_text())
            heartbeat['seen'] = True
            age = time.time()-value['time']
            if not 0 <= age <= HEARTBEAT_STALE_SECONDS:
                raise RuntimeError(f'Stale in-process VRAM heartbeat ({age:.1f} s)')
            return int(value['used_bytes'])
        if nvml_reader is not None:
            return nvml_reader.read()
        if selective_cpu:
            from human_fly.process_telemetry import read_selective_process_vram
            return read_selective_process_vram(cgroup, GPU_UUID)
        return read_vram(cgroup, gpu)
    overnight = args.gpu or getattr(args, "overnight", False)
    budget = seconds_available(datetime.now(ZONE), args.seconds, restrict_window=overnight)
    cgroup = own_cgroup()
    state_dir = ROOT / "artifacts" / "runtime"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Serialize compute jobs so the budget applies to the whole project.
    with (state_dir / "compute.lock").open("w") as lock, ExitStack() as resources:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if telemetry == 'nvml':
            from human_fly.nvml_telemetry import Reader
            nvml_reader = resources.enter_context(Reader(GPU_UUID))
        environment = dict(os.environ)
        if telemetry == 'inproc':
            heartbeat['path'] = state_dir/f"heartbeat-{os.getpid()}-{time.time_ns()}.json"
            environment['HUMAN_FLY_VRAM_HEARTBEAT'] = str(heartbeat['path'])
        environment.update({
            "CUDA_VISIBLE_DEVICES": GPU_UUID if gpu else "",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "GALLIUM_DRIVER": "llvmpipe",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "LP_NUM_THREADS": "2",
            "TMPDIR": str(SCRATCH),
            "MPLCONFIGDIR": str(SCRATCH.parent / "cache/matplotlib"),
            "HUMAN_FLY_DEVICE": "cuda:0" if gpu else "cpu",
            "HUMAN_FLY_GPU_PACING_REQUIRED": "1" if paced else "0",
            "HUMAN_FLY_GPU_WORK_SECONDS": str(pacing['work_seconds']) if pacing else "0.005",
            "HUMAN_FLY_GPU_SLEEP_SECONDS": str(pacing['sleep_seconds']) if pacing else "0.010",
            "HUMAN_FLY_GPU_PACING_READY": "0",
            "HUMAN_FLY_TORCH_LIMIT_BYTES": "6000000000",
            "HUMAN_FLY_JOB_DEADLINE_EPOCH": str(time.time() + budget - 5),
        })
        if not SCRATCH.is_dir():
            raise RuntimeError(f"Create the authorized scratch directory: {SCRATCH}")
        monitor = gpu or verify_cpu
        if monitor:
            used = read_usage(cgroup)
            stop_bytes, _ = gpu_budget(datetime.now(ZONE), paced)
            if used >= stop_bytes or (verify_cpu and used > 0):
                raise RuntimeError('VRAM budget is already occupied; refusing to launch')
        started = datetime.now(ZONE)
        deadline = time.monotonic() + budget
        wall_deadline = compute_deadline(started) if overnight else None
        log_path = state_dir / f"{started:%Y%m%dT%H%M%S}-{os.getpid()}.jsonl"
        with log_path.open("x") as log:
            def record(event, **fields):
                entry = {"event": event, "time": datetime.now(ZONE).isoformat(), **fields}
                log.write(json.dumps(entry) + "\n")
                log.flush()
            stop_bytes, max_bytes = gpu_budget(started, paced)
            record("start", command=args.command, seconds=budget, gpu=gpu,
                   telemetry=telemetry,
                   overnight=overnight, paced_gpu=paced,
                   pacing=pacing,
                   accounting="whole-device upper bound; single authorized GPU inventory verified" if gpu else "selective owned process list; single GPU inventory" if selective_cpu else "owned scope processes",
                   supervisor_pid=os.getpid(), supervisor_start_ticks=Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19],
                   cgroup=str(cgroup), vram_stop_bytes=stop_bytes, vram_max_bytes=max_bytes, verify_cpu=verify_cpu, verify_cpu_selective=selective_cpu)
            proc = subprocess.Popen(args.command, env=environment, start_new_session=True)
            reason = "completed"
            peak = 0
            def interrupted(signum, frame):
                raise InterruptedError(f"Received signal {signum}")
            previous = {s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)}
            try:
                while proc.poll() is None:
                    if time.monotonic() >= deadline or (wall_deadline and datetime.now(ZONE) >= wall_deadline):
                        reason = "timeout"
                        break
                    if monitor:
                        used = read_usage(cgroup)
                        stop_bytes, _ = gpu_budget(datetime.now(ZONE), paced)
                        peak = max(peak, used)
                        record("vram", used_bytes=used)
                        if used >= stop_bytes or (verify_cpu and used > 0):
                            reason = "vram_watchdog"
                            break
                    time.sleep(0.25)
            except (Exception, KeyboardInterrupt) as error:
                reason = "supervision_error"
                record("error", detail=str(error))
            finally:
                # Prevent a second signal from interrupting cleanup.
                for s in previous:
                    signal.signal(s, signal.SIG_IGN)
                stop_group(proc)
                for s, handler in previous.items():
                    signal.signal(s, handler)
                record("finish", reason=reason, returncode=proc.returncode,
                       peak_vram_bytes=peak if monitor else None)
            print(f"Runtime record: {log_path}", flush=True)
            return proc.returncode if reason == "completed" else 124


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--gpu", action="store_true", help="GPU compute; restricted to the overnight window")
    parser.add_argument("--gpu-telemetry", choices=['cli','nvml','inproc'], default='cli',
                        help="Whole-device reader; opt-in NVML is night-only and keeps the three-second deadline; "
                             "inproc reads the job's own cudaMemGetInfo heartbeat (human_fly.vram_heartbeat), failing closed after 20 s staleness")
    parser.add_argument("--gpu-day-trial", action="store_true", help="Owner-authorised unpaced daytime GPU trial, at most 30 minutes, night VRAM budget; needs HF_DAY_GPU_TRIAL=<today>")
    parser.add_argument("--gpu-daytime", action="store_true", help="Paced GPU work, at most 30 minutes; synchronized yields and daytime VRAM budget")
    parser.add_argument("--gpu-work-ms", type=float, default=5., help="With --gpu-daytime: accumulated work target, positive and at most 20 ms; default 5")
    parser.add_argument("--gpu-pause-ms", type=float, default=10., help="With --gpu-daytime: synchronized pause after the work target; 1–1000 ms, default 10")
    parser.add_argument("--overnight", action="store_true", help="Apply overnight start/shutdown gates to a CPU batch too")
    parser.add_argument("--verify-cpu", action="store_true", help="Monitor GPU telemetry and stop on any project GPU allocation")
    parser.add_argument("--verify-cpu-selective", action="store_true", help="Qualified strict process-only CPU accounting; includes graphics and keeps three-second refusal")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("Provide a command after --")
    if sum((args.gpu, args.gpu_daytime, args.verify_cpu, args.verify_cpu_selective))>1:
        parser.error("Choose only one GPU or CPU verification mode")
    try:
        return run(args)
    except (ValueError, RuntimeError, BlockingIOError) as error:
        parser.exit(2, f"Refusing experiment: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
