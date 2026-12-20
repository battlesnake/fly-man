"""Paired prospective physical cases and source-cluster descriptive statistics."""
import numpy as np

VERSION = 'common-native-evaluation-v1'
CONDITIONS = ('calm', 'wind', 'lateral', 'back', 'mixed')
DT = .02
HORIZON = 1500
FALL_TAIL = 75


def cases():
    rng = np.random.default_rng(61106200)
    starts = [(source, int(index)) for source in range(40, 50)
              for index in rng.choice(np.arange(50, 301), 10, replace=False)]
    result = []
    for condition_index, condition in enumerate(CONDITIONS):
        for case_id, (source, index) in enumerate(starts):
            seed = 61106300 + 1000*condition_index + case_id
            noise = np.random.default_rng(seed)
            case = dict(id=f'{condition}-{case_id:03d}', pair=case_id, condition=condition,
                        source_seed=source, source_index=index, rng_seed=seed, pulses=[])
            if condition in ('lateral', 'back', 'mixed'):
                start = int(noise.integers(100, 151))
                for _ in range(5 if condition == 'mixed' else 1):
                    if condition == 'lateral':
                        duration = int(noise.integers(5, 11))
                        force = [0., (-1. if case_id % 2 else 1.)*float(noise.uniform(20, 140)), 0.]
                    elif condition == 'back':
                        duration = int(noise.integers(30, 61))
                        force = [float(noise.uniform(30, 90)), 0., 0.]
                    else:
                        duration = int(noise.integers(5, 41))
                        angle, strength = float(noise.uniform(-np.pi, np.pi)), float(noise.uniform(30, 180))
                        force = [strength*np.cos(angle), strength*np.sin(angle), 0.]
                    body = 'thoracic1' if condition == 'back' else str(noise.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                    case['pulses'].append(dict(start_tick=start, duration_ticks=duration, body=body, force=force))
                    start += duration + int(noise.integers(100, 201))
            result.append(case)
    return result


def schedule(case):
    force = np.zeros((HORIZON + FALL_TAIL, 3), dtype=np.float64)
    bodies = ['thoracic1'] * len(force)
    if case['condition'] == 'wind':
        rng = np.random.default_rng(case['rng_seed'])
        eta = np.zeros(2)
        for tick in range(25, 1400):
            eta = np.clip(.98*eta + 5*np.sqrt(1-.98**2)*rng.standard_normal(2), -15., 15.)
            force[tick, :2] = eta
    for pulse in case['pulses']:
        start, end = pulse['start_tick'], pulse['start_tick'] + pulse['duration_ticks']
        if not 0 <= start < end <= HORIZON or np.any(force[start:end]):
            raise ValueError('Overlapping or out-of-horizon pulse')
        force[start:end] = pulse['force']
        bodies[start:end] = [pulse['body']] * (end-start)
    return force, bodies


def should_continue(tick, first_fall_tick, horizon=HORIZON):
    return tick < (horizon if first_fall_tick is None else first_fall_tick + FALL_TAIL)


class RollTolerantFallTracker:
    """Opt-in fall detector with a bounded recovery grace window for deliberate roll maneuvers."""

    def __init__(
        self,
        *,
        roll_grace_s: float = 0.0,
        pelvis_fall_z: float = 0.40,
        recover_pelvis_z: float = 0.72,
        recover_upright: float = 0.75,
        recover_hold_ticks: int = 15,
        dt: float = DT,
    ):
        self.roll_grace_s = float(roll_grace_s)
        self.pelvis_fall_z = float(pelvis_fall_z)
        self.recover_pelvis_z = float(recover_pelvis_z)
        self.recover_upright = float(recover_upright)
        self.recover_hold_ticks = max(1, int(recover_hold_ticks))
        self.dt = float(dt)
        self.first_failure: float | None = None
        self._grace_start_time: float | None = None
        self._recovered_ticks: int = 0

    def update(
        self,
        *,
        sim_time: float,
        pelvis_z: float,
        upright: float,
        monitor_failure: bool = False,
        in_roll_zone: bool = False,
    ) -> float | None:
        """Advance fall state by one control tick and return `first_failure` if latched."""
        if self.first_failure is not None:
            return self.first_failure

        fall_trigger = bool(monitor_failure or (float(pelvis_z) < self.pelvis_fall_z))
        if self.roll_grace_s <= 0.0 or (not in_roll_zone and self._grace_start_time is None):
            if fall_trigger:
                self.first_failure = float(sim_time)
            return self.first_failure

        if self._grace_start_time is None:
            if fall_trigger:
                self._grace_start_time = float(sim_time)
                self._recovered_ticks = 0
            return None

        if float(pelvis_z) >= self.recover_pelvis_z and float(upright) >= self.recover_upright:
            self._recovered_ticks += 1
            if self._recovered_ticks >= self.recover_hold_ticks:
                self._grace_start_time = None
                self._recovered_ticks = 0
                return None
        else:
            self._recovered_ticks = 0

        if (float(sim_time) - self._grace_start_time) >= self.roll_grace_s - 1e-9:
            self.first_failure = self._grace_start_time
        return self.first_failure

    def finalize(self) -> float | None:
        """Latch a fall if the rollout ended while still mid-unrecovered roll."""
        if self.first_failure is None and self._grace_start_time is not None:
            self.first_failure = self._grace_start_time
        return self.first_failure


class RecoverableFallTracker:
    """Tracks falls without immediate termination; allows recovery within `max_down_s`."""

    def __init__(
        self,
        *,
        max_down_s: float = 6.0,
        pelvis_fall_z: float = 0.45,
        fall_upright: float = 0.45,
        recover_pelvis_z: float = 0.74,
        recover_upright: float = 0.78,
        recover_hold_ticks: int = 15,
        fall_penalty: float = 2.5,
        unrecovered_penalty: float = 8.0,
        dt: float = DT,
    ):
        self.max_down_s = float(max_down_s)
        self.pelvis_fall_z = float(pelvis_fall_z)
        self.fall_upright = float(fall_upright)
        self.recover_pelvis_z = float(recover_pelvis_z)
        self.recover_upright = float(recover_upright)
        self.recover_hold_ticks = max(1, int(recover_hold_ticks))
        self.fall_penalty = float(fall_penalty)
        self.unrecovered_penalty = float(unrecovered_penalty)
        self.dt = float(dt)
        self.events: list[dict] = []
        self._active_idx: int | None = None
        self._recovered_ticks: int = 0
        self.timed_out: bool = False

    def update(
        self,
        *,
        sim_time: float,
        pelvis_z: float,
        upright: float,
        monitor_failure: bool = False,
        local_ground_z: float = 0.0,
    ) -> dict:
        """Advance state by one control tick and return live fall/recovery status."""
        t = float(sim_time)
        rel_pz = float(pelvis_z) - float(local_ground_z)
        up = float(upright)
        is_fallen_pose = bool(monitor_failure or (rel_pz < self.pelvis_fall_z) or (up < self.fall_upright))

        if self._active_idx is None:
            if is_fallen_pose and not self.timed_out:
                self._active_idx = len(self.events)
                self.events.append({
                    'fall_time': round(t, 4),
                    'recovered_time': None,
                    'down_duration_s': 0.0,
                    'recovered': False,
                })
                self._recovered_ticks = 0
            return dict(is_down=(self._active_idx is not None), timed_out=self.timed_out, just_recovered=False)

        ev = self.events[self._active_idx]
        ev['down_duration_s'] = round(max(0.0, t - float(ev['fall_time'])), 4)
        just_recovered = False
        if (rel_pz >= self.recover_pelvis_z) and (up >= self.recover_upright):
            self._recovered_ticks += 1
            if self._recovered_ticks >= self.recover_hold_ticks:
                ev['recovered_time'] = round(t, 4)
                ev['recovered'] = True
                self._active_idx = None
                self._recovered_ticks = 0
                just_recovered = True
        else:
            self._recovered_ticks = 0
            if ev['down_duration_s'] >= self.max_down_s - 1e-9:
                self.timed_out = True

        return dict(is_down=(self._active_idx is not None), timed_out=self.timed_out, just_recovered=just_recovered)

    def finalize(self, sim_time: float) -> dict:
        """Finalize episode accounting; an active fall at horizon counts as unrecovered."""
        if self._active_idx is not None:
            ev = self.events[self._active_idx]
            ev['down_duration_s'] = round(max(0.0, float(sim_time) - float(ev['fall_time'])), 4)
            if ev['down_duration_s'] >= self.max_down_s - 1e-9:
                self.timed_out = True
        return self.summary()

    def summary(self) -> dict:
        """Return fall counts, recovery rate, score penalty, and per-fall events."""
        n_falls = len(self.events)
        n_rec = sum(1 for e in self.events if e.get('recovered'))
        n_unrec = n_falls - n_rec
        penalty = n_falls * self.fall_penalty + n_unrec * self.unrecovered_penalty
        first_t = float(self.events[0]['fall_time']) if self.events else None
        first_unrec = next((float(e['fall_time']) for e in self.events if not e.get('recovered')), None)
        return dict(
            fall_count=n_falls,
            recovered_falls=n_rec,
            unrecovered_falls=n_unrec,
            timed_out=bool(self.timed_out),
            first_fall_time=first_t,
            first_unrecovered_time=first_unrec,
            score_penalty=round(penalty, 4),
            events=[dict(e) for e in self.events],
        )


def failure_outcome(fall, invalid, observed, horizon=30.):
    events = [(min(float(t), horizon), kind) for t, kind in ((fall, 'physical_fall'), (invalid, 'invalid'))
              if t is not None and t <= horizon+1e-8]
    if events:
        t, kind = min(events)
        return dict(time=t, event=True, reason=kind)
    if observed < horizon-1e-8:
        raise ValueError('An incomplete trial is not normal censoring')
    return dict(time=horizon, event=False, reason='horizon')


def clustered_summary(rows, *, reference=None, resamples=2000, seed=61106400):
    """Equal source weighting; paired differences share the sampled clusters."""
    from human_fly.evaluation_statistics import survival_curve, wilson
    if len({r['case']['id'] for r in rows}) != len(rows) or not rows:
        raise ValueError('Unique nonempty case rows required')
    if len({r['case']['condition'] for r in rows}) != 1:
        raise ValueError('Summarize one physical condition at a time')
    sources = sorted({r['case']['source_seed'] for r in rows})
    def values(items):
        return np.asarray([[r['outcome']['time'], float(not r['outcome']['event']),
                            r['forward_progress_m'], r['mean_com_velocity_error_m_s']] for r in items])
    matrix = np.stack([values([r for r in rows if r['case']['source_seed'] == s]).mean(0) for s in sources])
    differences = reference is not None
    if reference is not None:
        by_id = {r['case']['id']: r for r in reference}
        if len(by_id) != len(reference) or set(by_id) != {r['case']['id'] for r in rows}:
            raise ValueError('Paired comparisons require identical case IDs')
        for r in rows:
            if r['case'] != by_id[r['case']['id']]['case']:
                raise ValueError('Paired physical starts/schedules differ')
        matrix -= np.stack([values([by_id[r['case']['id']] for r in rows if r['case']['source_seed'] == s]).mean(0) for s in sources])
    rng = np.random.default_rng(seed)
    boot = matrix[rng.integers(len(sources), size=(resamples, len(sources)))].mean(1)
    names = ('restricted_mean_seconds', 'survival_fraction', 'forward_progress_m', 'mean_com_velocity_error_m_s')
    result = dict(source_clusters=len(sources), cases=len(rows), paired_difference=differences,
                  bootstrap_seed=seed, resamples=resamples,
                  estimates={name: dict(mean=float(matrix[:, i].mean()),
                      cluster_percentile_95=np.quantile(boot[:, i], [.025, .975]).tolist()) for i, name in enumerate(names)})
    if not differences:
        count = sum(not r['outcome']['event'] for r in rows)
        result.update(survival=survival_curve([(r['outcome']['time'], r['outcome']['event']) for r in rows], 30.),
                      survivors=count, unclustered_descriptive_wilson_95=wilson(count, len(rows)),
                      physical_falls=sum(r['first_failure_time'] is not None for r in rows),
                      invalid_trials=sum(r['invalid'] is not None for r in rows))
    return result
