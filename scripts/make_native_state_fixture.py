"""Regenerate the small native-state fixture used by the batched observation and
mechanics parity tests (the original states under
artifacts/verification/full-recurrent-mobility-20261107/native were deleted in
the 10 November disk cleanup). Three free-root integration states from a
training walking source (seed 10): the reset state, and after 25 and 60 clock
teacher decisions with a lateral push, so velocities and contacts are non-trivial.
Written to tests/fixtures/native-states.npz (tracked in git). Also records the 60
native transitions (mechanics after each step, muscle controls, command, fall flag
and the native task_objective reward and terms) to tests/fixtures/native-rewards.npz
for the batched reward parity test (replacing native-task-recorder-20261107)."""
import json

import numpy as np


def main():
    from human_fly.teacher_distillation import state
    from human_fly.common_teacher_review import TeacherReviewWorld
    w = TeacherReviewWorld()
    force = np.zeros((200, 3)); force[30:40, 1] = 60.
    w.scheduled_force, w.scheduled_bodies = force, ['thoracic1']*200
    w.reset(10, index=120, disturbance=None)
    from human_fly.common_native_review import Mechanics
    from human_fly.task_objective import reward
    mech = Mechanics(w)
    command = np.asarray(w.command, dtype=np.float32)
    rec = {k: [] for k in ('com_velocity', 'angular_momentum', 'upright', 'pelvis_height', 'controls', 'terminated', 'reward')}
    terms_log = {}
    states = [state(w.model, w.data)]
    for k in range(60):
        _, info = w.step(np.clip(np.asarray(w.teacher_action(), dtype=np.float64), -1, 1))
        m = mech.sample(w); fell = w.first_failure is not None
        total, terms = reward({key: m[key] for key in ('com_velocity', 'angular_momentum', 'upright', 'pelvis_height')},
                              np.asarray(info['control']), command[12:14], fell)
        for key in ('com_velocity', 'angular_momentum', 'upright', 'pelvis_height'):
            rec[key].append(m[key])
        rec['controls'].append(np.asarray(info['control'])); rec['terminated'].append(fell); rec['reward'].append(total)
        for key, v in terms.items():
            terms_log.setdefault(key, []).append(v)
        if k+1 in (25, 60):
            states.append(state(w.model, w.data))
    assert w.first_failure is None
    np.savez_compressed('tests/fixtures/native-rewards.npz', command=np.repeat(command[None], 60, 0),
                        **{k: np.asarray(v) for k, v in rec.items()}, **{'term__'+k: np.asarray(v) for k, v in terms_log.items()})
    np.savez_compressed('tests/fixtures/native-states.npz', integration_state=np.asarray(states),
                        command=np.repeat(command[None], 3, 0))
    print(json.dumps(dict(states=len(states), command=command.tolist())))


if __name__ == '__main__':
    main()
