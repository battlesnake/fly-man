"""Bind the independent curriculum to the unchanged qualified CPU task runner."""
from contextlib import contextmanager

from human_fly import mobility_run
from human_fly.mobility_recording import MobilityRecorder


@contextmanager
def routed_runner():
    from scripts import train_native_task as runner
    replacements = dict(SETTINGS=mobility_run.SETTINGS, load_spec=mobility_run.load_spec,
                        previous_segment=mobility_run.previous_segment,
                        reset_case=mobility_run.reset_case, TaskRecorder=MobilityRecorder)
    previous = {name: getattr(runner, name) for name in replacements}
    try:
        for name, value in replacements.items(): setattr(runner, name, value)
        yield runner
    finally:
        for name, value in previous.items(): setattr(runner, name, value)


def main():
    with routed_runner() as runner:
        runner.main()


if __name__ == '__main__': main()
