"""Prospective saved-trace acquisition metrics; no policy or training imports."""
import numpy as np


def assess_velocity_trace(time, com_velocity, command, *, fall_time=None,
                          numerical_invalid=False, horizon=30., transitions=()):
    """Commands are those executed during each interval, not next-step targets.

    Full-fall tails may be present, but never contribute to terminal task success.
    Transition records contain end_time, destination_velocity and hold_end_time.
    Settling requires .5 s continuously within .15 m/s during a completed hold.
    """
    t = np.asarray(time, dtype=np.float64)
    v, c = np.asarray(com_velocity, dtype=np.float64), np.asarray(command, dtype=np.float64)
    if (t.ndim != 1 or len(t) == 0 or v.shape != (len(t), 3) or c.shape != (len(t), 2)
            or not np.isfinite(np.r_[t, v.ravel(), c.ravel()]).all()
            or np.any(np.diff(t) <= 0) or abs(t[0]-.02) > 1e-7 or horizon <= 0
            or not isinstance(numerical_invalid, (bool, np.bool_))):
        raise ValueError('Expected finite ordered post-step times and aligned measured/command velocities')
    if len(t) > 1 and not np.allclose(np.diff(t), .02, rtol=0, atol=1e-7):
        raise ValueError('This metric requires uncropped consecutive 20 ms records')
    if fall_time is not None and (not np.isfinite(fall_time) or fall_time < 0 or fall_time > t[-1]+1e-7):
        raise ValueError('Fall time is outside the observed trajectory')
    survives = bool(not numerical_invalid and fall_time is None and t[-1] >= horizon-1e-7)
    failure_free = min(horizon, float(t[-1]), float(fall_time) if fall_time is not None else horizon)
    error = np.linalg.norm(v[:, :2]-c, axis=1)
    terminal = (t > horizon-5.+1e-7) & (t <= horizon+1e-7)
    mean_error = float(error[terminal].mean()) if survives and terminal.sum() == 250 else None
    stop = bool(terminal.any() and np.all(c[terminal] == 0))
    threshold = .10 if stop else .15
    settled = []
    for item in transitions:
        end, hold_end = float(item['end_time']), float(item['hold_end_time'])
        goal = np.asarray(item['destination_velocity'], dtype=np.float64)
        if goal.shape != (2,) or not np.isfinite(goal).all() or not 0 <= end < hold_end <= horizon:
            raise ValueError('Invalid declared transition hold')
        # At t=end the recorded command was the preceding interval's command;
        # assess only later samples which actually execute the destination.
        indices = np.flatnonzero((t > end+1e-7) & (t <= min(hold_end, failure_free)+1e-7))
        run = 0
        settled_at = None
        for i in indices:
            correct_command = np.allclose(c[i], goal, rtol=0, atol=1e-6)
            good = correct_command and np.linalg.norm(v[i, :2]-goal) <= .15
            run = run+1 if good else 0
            if run == 25:
                settled_at = float(t[i]-end)
                break
        settled.append(dict(end_time=end, hold_end_time=hold_end,
                            hold_observed_through=min(float(t[-1]), failure_free, hold_end),
                            settled=settled_at is not None, settling_seconds=settled_at))
    return dict(horizon_survivor=survives, failure_free_seconds=failure_free,
                numerical_invalid=bool(numerical_invalid), fall_time=fall_time,
                terminal_velocity_error=mean_error, terminal_threshold=threshold,
                velocity_success=bool(mean_error is not None and mean_error <= threshold),
                transitions=settled,
                acquisition_success=bool(survives and mean_error is not None and
                    mean_error <= threshold and all(x['settled'] for x in settled)),
                interpretation='Movement acquisition metric; not disturbance recovery or controller promotion.')
