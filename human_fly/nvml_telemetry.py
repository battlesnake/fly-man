"""Persistent, read-only memory telemetry with a bounded parent-side deadline.

The helper may block inside the driver. The parent never does: each response has
the same three-second limit as the CLI monitor, with no stale-sample fallback.
No CUDA context or GPU computation is created here.
"""
import ctypes as C
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time


class CallTrace:
    """Optional exclusive diagnostic file; never a source of memory samples."""
    def __init__(self, path=None):
        self.stream = None if path is None else Path(path).open('x', buffering=1)
        self.sequence = 0

    def call(self, name, fn, *args):
        if self.stream is None:
            return fn(*args)
        self.sequence += 1
        sequence = self.sequence
        def record(event, **fields):
            self.stream.write(json.dumps(dict(event=event, call=name, sequence=sequence,
                pid=os.getpid(), monotonic=time.monotonic(), wall_time=time.time(), **fields))+'\n')
        record('begin')
        try:
            result = fn(*args)
        except BaseException as error:
            record('error', error=repr(error))
            raise
        record('end')
        return result

    def close(self):
        if self.stream is not None:
            self.stream.close()


def memory_bound(sample, expected_uuid):
    if type(sample.get('count')) is not int or sample['count'] != 1 or sample.get('uuid') != expected_uuid:
        raise RuntimeError('Expected exactly the authorized GPU in NVML inventory')
    total, free = sample.get('total'), sample.get('free')
    if type(total) is not int or type(free) is not int or total <= 0 or not 0 <= free <= total:
        raise RuntimeError('Invalid NVML whole-device memory counters')
    return total-free  # Includes reserved memory, graphics and unrelated allocations.


class Reader:
    def __init__(self, expected_uuid, *, timeout=3., command=None):
        self.uuid, self.timeout = expected_uuid, timeout
        self.command = command or [sys.executable, '-u', '-m', __name__, '--worker']
        self.proc = None
        self.failed = False

    def __enter__(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env={**os.environ, 'CUDA_VISIBLE_DEVICES':''})
        return self

    def read(self):
        if self.failed:
            raise RuntimeError('NVML reader failed previously; stale replies cannot be reused')
        try:
            return self._read()
        except Exception:
            self.failed = True
            raise

    def diagnostics(self):
        """Linux-local evidence only; never invoke a Windows or GPU query here."""
        result={'helper_pid':self.proc.pid,'helper_exit':self.proc.poll()}
        paths={'helper_stat':Path(f'/proc/{self.proc.pid}/stat'),
               'helper_wchan':Path(f'/proc/{self.proc.pid}/wchan')}
        try:
            group=next(line.split(':',2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
            for name in ('cpu.stat','cpu.pressure','memory.events'):
                paths[name]=Path('/sys/fs/cgroup')/group.lstrip('/')/name
        except (OSError,StopIteration):pass
        for name,path in paths.items():
            try:result[name]=path.read_text()[:2048]
            except OSError as error:result[name]=type(error).__name__
        return result

    def _read(self):
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError('NVML telemetry helper is not running')
        self.proc.stdin.write(b'\n');self.proc.stdin.flush()
        deadline=time.monotonic()+self.timeout;buffer=b''
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdout,selectors.EVENT_READ)
            while b'\n' not in buffer:
                remaining=deadline-time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError('NVML memory query exceeded response deadline; Linux diagnostics: '+json.dumps(self.diagnostics()))
                block=os.read(self.proc.stdout.fileno(),4096)
                if not block:raise RuntimeError('NVML helper exited before memory response')
                buffer+=block
                if len(buffer)>4096:raise RuntimeError('Oversized NVML response')
        if buffer.count(b'\n') != 1 or not buffer.endswith(b'\n'):
            raise RuntimeError('Unexpected NVML response framing')
        sample=json.loads(buffer)
        if 'error' in sample:raise RuntimeError('NVML query failed: '+sample['error'])
        return memory_bound(sample,self.uuid)

    def __exit__(self, *exc):
        if self.proc is None:return
        self.proc.stdin.close()
        try:self.proc.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            self.proc.kill();self.proc.wait(timeout=1)
        self.proc.stdout.close()


class Memory(C.Structure):
    _fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]


def worker():
    # Official NVML ABI: memory.total/free are bytes, not the CLI's rounded MiB.
    # https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html
    # Opt-in instrumentation isolates the blocked ABI call without invoking any
    # extra query, changing the three-second deadline, or accepting stale data.
    trace=CallTrace(os.environ.get('HUMAN_FLY_NVML_TRACE'))
    api=trace.call('dlopen',C.CDLL,'libnvidia-ml.so.1')
    def bind(name,args):
        fn=getattr(api,name);fn.argtypes=args;fn.restype=C.c_int
        def call(*values):
            def invoke():
                code=fn(*values)
                if code:raise RuntimeError(f'{name}: NVML status {code}')
            return trace.call(name,invoke)
        return call
    init=bind('nvmlInit_v2',[]);shutdown=bind('nvmlShutdown',[])
    count=bind('nvmlDeviceGetCount_v2',[C.POINTER(C.c_uint)])
    handle=bind('nvmlDeviceGetHandleByIndex_v2',[C.c_uint,C.POINTER(C.c_void_p)])
    identity=bind('nvmlDeviceGetUUID',[C.c_void_p,C.POINTER(C.c_char),C.c_uint])
    memory=bind('nvmlDeviceGetMemoryInfo',[C.c_void_p,C.POINTER(Memory)])
    init()
    try:
        for _ in sys.stdin:
            try:
                n=C.c_uint();count(C.byref(n))
                if n.value != 1:raise RuntimeError(f'Expected one GPU; found {n.value}')
                device=C.c_void_p();handle(0,C.byref(device))
                uuid=C.create_string_buffer(96);identity(device,uuid,len(uuid))
                m=Memory();memory(device,C.byref(m))
                reply=dict(count=n.value,uuid=uuid.value.decode(),total=m.total,free=m.free)
            except Exception as error:
                print(json.dumps(dict(error=str(error))),flush=True);return
            print(json.dumps(reply),flush=True)
    finally:
        try:shutdown()
        finally:trace.close()


if __name__=='__main__':
    if sys.argv[1:] != ['--worker']:raise SystemExit('Internal read-only worker only')
    worker()
