"""Desktop-safe WSL2/WDDM GPU pacer and stall circuit-breaker.

Prevents WSL2 /dev/dxg VMBus & Windows dxgkrnl/dwm lockups by:
1. Forbidding monolithic CUDA graphs.
2. Splitting GPU work into short (< 2-4 ms) synchronized micro-bursts so every
   submission fits inside a fraction of a 16.7 ms desktop frame.
3. Explicitly draining both Warp and PyTorch CUDA streams before sleeping on CPU,
   leaving /dev/dxg completely idle for >= pause_ms between bursts (>65% idle duty).
4. Adaptive backoff + circuit breaker: if any synchronized burst exceeds slow_ms
   (indicating WDDM contention or P-state stall), pause_ms scales up automatically;
   if repeated severe stalls (> abort_ms) occur, raises WddmStallError so the job
   checkpoints and exits cleanly long before Windows TDR (2000 ms) or desktop freeze.
"""
import time


class WddmStallError(RuntimeError):
    pass


class GentleGpuPacer:
    def __init__(
        self,
        torch_mod,
        wp_mod=None,
        *,
        enabled: bool = True,
        pause_ms: float = 8.0,
        substep_pause_ms: float = 3.0,
        slow_ms: float = 18.0,
        abort_ms: float = 400.0,
        max_abort_strikes: int = 3,
        warmup_bursts: int = 24,
    ):
        self.torch = torch_mod
        self.wp = wp_mod
        self.enabled = bool(enabled)
        self.base_pause_s = max(0.001, pause_ms / 1000.0)
        self.substep_pause_s = max(0.001, substep_pause_ms / 1000.0)
        self.current_pause_s = self.base_pause_s
        self.slow_s = slow_ms / 1000.0
        self.abort_s = abort_ms / 1000.0
        self.max_strikes = max_abort_strikes
        self.warmup_bursts = max(0, int(warmup_bursts))
        self.strikes = 0
        self.bursts = 0
        self.work_s = 0.0
        self.sync_s = 0.0
        self.sleep_s = 0.0
        self.max_burst_s = 0.0
        self.max_sync_s = 0.0
        self.warmup_max_burst_s = 0.0
        self._t0 = time.monotonic()

    def mark_start(self):
        self._t0 = time.monotonic()

    def sync_and_yield(self, *, substep: bool = False):
        if not self.enabled:
            return
        has_gpu = (self.wp is not None) or (self.torch is not None and self.torch.cuda.is_available())
        t_sync0 = time.monotonic()
        if self.wp is not None:
            self.wp.synchronize()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        t_sync1 = time.monotonic()
        wall_dt = t_sync1 - self._t0
        sync_dt = (t_sync1 - t_sync0) if has_gpu else wall_dt
        # Under heavy multi-tenant CPU pressure on Linux CFS, wall_dt can include CPU runqueue
        # preemption while the GPU is idle; sync_dt directly measures /dev/dxg + GPU drain time.
        probe_dt = sync_dt if has_gpu else wall_dt
        self.bursts += 1
        in_warmup = self.bursts <= self.warmup_bursts
        if in_warmup:
            if wall_dt > self.warmup_max_burst_s:
                self.warmup_max_burst_s = wall_dt
        else:
            self.work_s += wall_dt
            self.sync_s += sync_dt
            if wall_dt > self.max_burst_s:
                self.max_burst_s = wall_dt
            if sync_dt > self.max_sync_s:
                self.max_sync_s = sync_dt

            if probe_dt >= self.abort_s:
                self.strikes += 1
                self.current_pause_s = min(0.050, self.current_pause_s * 2.0)
                if self.strikes >= self.max_strikes:
                    raise WddmStallError(
                        f'WDDM stall circuit-breaker tripped: {self.strikes} GPU syncs >= {self.abort_s*1000:.0f} ms '
                        f'(last sync {probe_dt*1000:.1f} ms, wall {wall_dt*1000:.1f} ms)'
                    )
            elif probe_dt > self.slow_s:
                self.current_pause_s = min(0.040, self.current_pause_s * 1.25)
            else:
                # Gently relax back toward base_pause_s when GPU drain is crisp (< slow_s)
                self.current_pause_s = max(self.base_pause_s, self.current_pause_s * 0.98)
                if self.strikes > 0 and self.bursts % 100 == 0:
                    self.strikes -= 1

        pause = self.substep_pause_s if substep else self.current_pause_s
        t_sleep = time.monotonic()
        time.sleep(pause)
        slept = time.monotonic() - t_sleep
        if not in_warmup:
            self.sleep_s += slept
        self._t0 = time.monotonic()

    def stats(self) -> dict:
        total_wall = self.work_s + self.sleep_s
        total_gpu = self.sync_s + self.sleep_s
        return dict(
            bursts=self.bursts,
            gpu_sync_duty=round(self.sync_s / max(total_gpu, 1e-9), 3),
            gpu_duty=round(self.work_s / max(total_wall, 1e-9), 3),
            max_sync_ms=round(self.max_sync_s * 1000.0, 2),
            max_burst_ms=round(self.max_burst_s * 1000.0, 2),
            warmup_max_ms=round(self.warmup_max_burst_s * 1000.0, 2),
            pause_ms=round(self.current_pause_s * 1000.0, 2),
            strikes=self.strikes,
        )
