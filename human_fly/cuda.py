"""Conservative PyTorch allocation setup; runtime separately monitors total VRAM."""
import os

from human_fly.runtime import GPU_UUID


def configure_allocator(torch, limit_bytes=512_000_000):
    # Daytime permission additionally requires the instrumented pacing path.
    if os.environ.get('HUMAN_FLY_DEVICE') != 'cuda:0' or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise RuntimeError('CUDA experiments must use a supervised GPU launch path')
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1' and os.environ.get('HUMAN_FLY_GPU_PACING_READY') != '1':
        raise RuntimeError('Daytime CUDA allocation requires a registered synchronized pacer')
    allowed = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '0'))
    if not isinstance(limit_bytes, int) or not 0 < limit_bytes <= min(allowed, 6_000_000_000):
        raise ValueError('Invalid or excessive PyTorch allocator budget')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one visible authorized CUDA device')
    total = torch.cuda.get_device_properties(0).total_memory
    if limit_bytes > total - 1_000_000_000:
        raise ValueError('Insufficient device memory headroom')
    fraction = limit_bytes / total
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    if abs(torch.cuda.get_per_process_memory_fraction(0) - fraction) > 1e-9:
        raise RuntimeError('PyTorch allocator cap was not installed')
    return {'device': 'cuda:0', 'uuid': GPU_UUID, 'allocator_limit_bytes': limit_bytes,
            'physical_total_bytes': total, 'fraction': fraction,
            'scope': 'PyTorch allocator only; total project VRAM requires the external runtime watchdog'}
