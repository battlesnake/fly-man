"""Warp device synchronization for the same supervised cooperative duty cycle."""
import os
from human_fly.pacing import CudaPacer


def warp_pacer(wp):
    if os.environ.get('HUMAN_FLY_DEVICE') != 'cuda:0':
        raise RuntimeError('Warp GPU work requires the project runtime supervisor')
    # Torch inference remains on CPU in the compatibility workers. If moved to
    # CUDA later, its stream/context must also be drained before these pauses.
    return CudaPacer(None, 'cuda:0', synchronize=lambda: wp.synchronize_device('cuda:0'))


def capture_step(wp, mjw, model, data, pacer):
    """Capture ONE 2 ms physics step, never a whole 20 ms control interval.

    Callers warm compilation on disposable state first. Capture does not execute
    the graph. Synchronization must happen outside the capture context.
    """
    with pacer.block():
        with wp.ScopedCapture() as capture:
            mjw.step(model, data)
    return capture.graph


def advance(wp, graph, pacer, substeps=10, timing=None):
    for _ in range(substeps):
        with pacer.block():
            if timing is not None:wp.record_event(timing['before'])
            wp.capture_launch(graph)
            if timing is not None:wp.record_event(timing['after'])
        if timing is not None:
            milliseconds=wp.get_event_elapsed_time(timing['before'],timing['after'],synchronize=True)
            timing['milliseconds'].append(milliseconds)
            if milliseconds>20.:
                raise RuntimeError('Physics GPU block exceeds the declared 20 ms diagnostic ceiling')
