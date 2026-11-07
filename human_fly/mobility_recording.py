"""Add a checksummed command program to the unchanged physical task recorder."""
import json
from pathlib import Path

import numpy as np

from human_fly.mobility_curriculum import make_program, validate_program, velocity_at, exposure
from human_fly.native_task_recording import TaskRecorder
from human_fly.sequence_bank import write_json
from human_fly.task_objective import command
from human_fly.teacher_distillation import state


class MobilityRecorder(TaskRecorder):
    def __init__(self, world, groups, folder, *, velocity, horizon_ticks=1500):
        self.program = make_program(world.counters['episode_id'], world.counters['learning_decisions'])
        np.testing.assert_array_equal(np.asarray(velocity, dtype=np.float32), velocity_at(self.program, 0))
        super().__init__(world, groups, folder, velocity=velocity, horizon_ticks=horizon_ticks)

    def step(self, groups, *, next_velocity=None):
        if next_velocity is not None:
            raise ValueError('Only the sealed mobility program may supply commands')
        np.testing.assert_array_equal(self.command, command(velocity_at(self.program, self.tick)))
        return super().step(groups, next_velocity=velocity_at(self.program, self.tick+1))

    def save_snapshot(self, prefix):
        # Metadata only: the inherited snapshot contains native state, monitor,
        # previous measurement and current command. No new integrator or cache.
        super().save_snapshot(prefix)
        path = Path(prefix).with_suffix('.json')
        metadata = json.loads(path.read_text())
        metadata['mobility_program'] = self.program
        write_json(path, metadata)

    def restore_snapshot(self, prefix):
        metadata = json.loads(Path(prefix).with_suffix('.json').read_text())
        program = metadata['mobility_program']
        validate_program(program)
        if program['episode'] != self.world.counters['episode_id']:
            raise ValueError('Checkpoint belongs to a different mobility episode')
        np.testing.assert_array_equal(np.asarray(metadata['command'], dtype=np.float32),
                                      command(velocity_at(program, metadata['tick'])))
        # An episode straddling the global stage boundary keeps its original
        # program until the real episode ends, including across disk restores.
        self.program = program
        super().restore_snapshot(prefix)

    def finish(self):
        before = state(self.world.model, self.world.data)
        super().finish()
        np.testing.assert_array_equal(before, state(self.world.model, self.world.data))
        write_json(self.folder/'mobility-exposure.json',
                   exposure(self.program, self.start_tick, self.tick))
