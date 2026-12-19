"""In-process whole-device VRAM heartbeat for the runtime supervisor.

Under WSL2, an nvidia-smi query blocks in the driver for as long as a CUDA job
keeps the GPU busy (measured 9 Nov: one query stalled 46 s, released exactly at
job end), so supervisor-side polling fails during real work. The job itself can
call cudaMemGetInfo, which reports device-wide used memory (all processes, the
same upper-bound semantics as the conservative nvidia-smi query). A daemon
thread publishes it atomically; the supervisor fails closed on a stale or
over-budget heartbeat.
"""
import json
import os
import threading
import time


class Heartbeat:
    def __init__(self, torch, device=0, period=.25):
        self.path = os.environ.get('HUMAN_FLY_VRAM_HEARTBEAT')
        self.torch, self.device, self.period = torch, device, period
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        if self.path:
            self.beat()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def beat(self):
        if not self.path:
            return
        with self.lock:
            free, total = self.torch.cuda.mem_get_info(self.device)
            temporary = f'{self.path}.{threading.get_ident()}.tmp'
            with open(temporary, 'w') as stream:
                json.dump(dict(time=time.time(), used_bytes=int(total-free), total_bytes=int(total), pid=os.getpid()), stream)
            os.replace(temporary, self.path)

    def run(self):
        while not self.stopped.wait(self.period):
            self.beat()

    def close(self):
        self.stopped.set()
