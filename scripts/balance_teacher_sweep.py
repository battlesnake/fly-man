"""Feasibility sweep: phase-resynchronised teacher plus a capture-point style
balance offset, on TRAINING-source mirrors of the development disturbances.

Human walkers stabilise mainly by foot placement driven by the extrapolated
centre of mass (Hof 2005): excess velocity moves the next support in that
direction. The resync teacher anchors its horizontal position to the reference,
so it never sees drift. Here the anchored position is offset by
  delta = k * (v_body - v_reference)      (source-frame horizontal axes 0, 2)
so a velocity error appears to the tracking teacher as a position error it
corrects by stepping. In the scalar chart axis 0 is LATERAL and axis 2 is
FORWARD (human_fly/free_teacher.py maps translation[[2,1,0]]; resync_teacher.py
documents it; the 27 Nov axis probe measured mean chart qvel (-0.07, -0.01,
1.00) m/s in calm walking). Optionally the rhythm also adapts: the reference phase is
led by k_time * forward velocity error (clipped to +-0.1 s), or, more gently,
the step rate is modulated: a leaky phase lead with d(lead)/dt = k_rate * error
- lead / 1 s (clipped to +-0.15 s), as humans quicken or delay steps while
recovering. k has units of seconds (a capture-point time constant is
sqrt(h/g) ~ 0.3 s). Labels-only expert: the student still learns all muscle
commands through the fly graph.

Axis labelling (fixed 27 Nov 2026). Before the fix k_forward acted on chart axis
0 (lateral) and k_lateral on axis 2 (forward), and k_time and k_rate used the
LATERAL velocity error. Symmetric offset gains (k_forward == k_lateral, e.g. the
0.6:0.6 DAgger labeller) are unaffected; asymmetric cells of sweeps 2-3 had
their two gains swapped, and every k_time / k_rate cell of sweeps 1 and 3 ran on
lateral velocity. --legacy-axes reproduces the old behaviour.

Cases: development cases (pairs < --pairs) with source_seed - 30, i.e. the same
disturbance schedules on training sources 10-19. No development source is used.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

CASES = Path('artifacts/verification/common-native-review-20261106/cases.json')
_W = {}


def make_world():
    import torch
    from human_fly.resync_teacher import ResyncTeacherWorld

    class BalanceTeacherWorld(ResyncTeacherWorld):
        gains = (0., 0., 0., 0.)
        tau = 0.  # low-pass time constant (s) on the velocity error; 0 = raw pelvis velocity
        lead = 0.
        filtered = None
        # Additional offset in m in CHART order (axis 0 lateral, axis 2 forward), for
        # searched rescues (scripts/offset_search.py, which calls it forward, lateral).
        # Kept in chart order in both modes so that script's behaviour is unchanged.
        extra = np.zeros(2)
        # True: the pre-27-Nov axis use (k_forward on lateral axis 0, k_time/k_rate
        # on lateral velocity). False: k_forward on forward axis 2, timing on forward velocity.
        legacy_axes = False
        # Which body motion drives the offset: 'pelvis' (root, default), 'com'
        # (whole-body centre of mass, Hof's XcoM), 'head' (the vestibular
        # platform), or 'sway:a' = com + a*(head - pelvis), i.e. the centre of
        # mass plus a trunk-sway rate term.
        velocity_source = 'pelvis'
        _kin = None

        def body_velocities(self):
            """World-frame linear velocities of pelvis origin, head origin and
            whole-body centre of mass, from a private kinematics copy."""
            import mujoco
            m = self.model
            if self._kin is None:
                self._kin = mujoco.MjData(m)
                self._ids = (m.body('pelvis').id, m.body('head_neck').id)
            d = self._kin
            d.qpos[:], d.qvel[:] = self.data.qpos, self.data.qvel
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d); mujoco.mj_subtreeVel(m, d)
            out, res = {}, np.zeros(6)
            for name, i in zip(('pelvis', 'head'), self._ids):
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, i, res, 0)
                out[name] = res[3:].copy()
            out['com'] = d.subtree_linvel[1].copy()
            return out

        def source_shift(self):
            """Velocity of the chosen source minus the pelvis in the scalar chart's
            horizontal axes (0 lateral, 2 forward), in that order."""
            if self.velocity_source == 'pelvis':
                return np.zeros(2)
            v = self.body_velocities()
            if self.velocity_source.startswith('sway:'):
                target = v['com']+float(self.velocity_source[5:])*(v['head']-v['pelvis'])
            else:
                target = v[self.velocity_source]
            local = self.adapter.initial_rotation.T@(target-v['pelvis'])
            return local[[2, 0]]

        def set_case(self, case):
            super().set_case(case)
            self.lead, self.filtered = 0., None

        def reset(self, *args, **kwargs):
            self.lead, self.filtered = 0., None
            return super().reset(*args, **kwargs)

        def teacher_action(self):
            k_forward, k_lateral, k_time, k_rate = (tuple(self.gains)+(0., 0., 0., 0.))[:4]
            base = self.base
            # Chart axes: 0 lateral, 2 forward. fwd/lat index the chart; efwd/elat the
            # (axis 0, axis 2) error vector. Legacy treated axis 0 as forward.
            fwd, lat, efwd, elat = (0, 2, 0, 1) if self.legacy_axes else (2, 0, 1, 0)
            self.adapter.coordinates(self.data.qpos, self.data.qvel, self.adapter.current)
            phase, cost = self.estimator.update(self.adapter.current.qpos.copy(), self.adapter.current.qvel.copy())
            virtual = self.estimator.period + phase
            if k_time:
                # Step-timing adaptation: lead (or lag) the reference rhythm in
                # proportion to forward velocity error, so excess forward momentum
                # brings the next step sooner. The estimator still tracks the body.
                here0, _, _ = base.trajectory.query_batch(np.array([virtual, virtual+base.dt]), self.trajectory)
                v_ref = (here0[1, fwd]-here0[0, fwd])/base.dt
                virtual += float(np.clip(k_time*(self.adapter.current.qvel[fwd]-v_ref), -.1, .1))
            if k_rate:
                # Gentle rhythm adaptation: the step rate, not the phase, responds to
                # forward velocity error. A leaky integrator (time constant 1 s) builds
                # a phase lead while the body is pitched forward/fast and lets it decay
                # once recovered; no phase jumps.
                here0, _, _ = base.trajectory.query_batch(np.array([virtual, virtual+base.dt]), self.trajectory)
                v_ref = (here0[1, fwd]-here0[0, fwd])/base.dt
                rate = k_rate*(self.adapter.current.qvel[fwd]-v_ref)
                self.lead = float(np.clip(self.lead+base.dt*(rate-self.lead/1.), -.15, .15))
                virtual += self.lead
            times = virtual + base.dt + np.arange(6)*base.dt
            poses, positions, _ = base.trajectory.query_batch(times, self.trajectory)
            relative = positions[0, self.key_ids]-positions[0, base.pelvis_id]
            raw = self.adapter.observe(self.data, self.measurement, poses[0], poses[1:], relative)
            here, _, _ = base.trajectory.query_batch(np.array([virtual]), self.trajectory)
            ref_velocity = (poses[0, [0, 2]]-here[0, [0, 2]])/base.dt
            error = self.adapter.current.qvel[[0, 2]]+self.source_shift()-ref_velocity
            if self.tau > 0:
                # Smooth the within-step pelvis oscillation (humans act on whole-body
                # motion, not the pelvis bob): exponential low-pass, time constant tau.
                a = base.dt/(self.tau+base.dt)
                self.filtered = error.copy() if self.filtered is None else (1-a)*self.filtered+a*error
                error = self.filtered
            s = self.frame.slices['qpos']
            # One expression per axis (raw is float32: a separate += would round twice
            # and break bit-identity with pre-fix offset_search rollouts). extra and
            # error share the (axis 0, axis 2) order, so efwd/elat index both.
            raw[s.start+fwd] = here[0, fwd]+k_forward*error[efwd]+self.extra[efwd]
            raw[s.start+lat] = here[0, lat]+k_lateral*error[elat]+self.extra[elat]
            framed, _, _ = self.frame.transform(raw, base, reference_time=virtual+base.dt)
            with torch.inference_mode():
                action, _ = self.teacher.predict(self.normalization.normalize_obs(framed), deterministic=True)
            self.teacher_calls += 1
            self.phase_log.append((float(self.data.time-self.rollout_start), phase, cost))
            return action
    return BalanceTeacherWorld()


def gain_tag(x):
    """Folder / summary label of one gain: two decimals when that is exact (all
    earlier tags unchanged), otherwise the full value, so 0.025 and 0.03 differ."""
    t = f'{x:+.2f}'
    return t if float(t) == x else f'{x:+}'


def init():
    import torch
    torch.set_num_threads(1)


def run(job):
    from human_fly.common_teacher_review import record_teacher_case
    gains, source, case, folder, legacy = job
    if 'world' not in _W:
        _W['world'] = make_world()
    g = tuple(gains)+(0.,)*(5-len(gains))
    _W['world'].gains, _W['world'].tau, _W['world'].velocity_source = g[:4], g[4], source
    _W['world'].legacy_axes = legacy
    started = time.monotonic()
    result = record_teacher_case(_W['world'], case, folder)
    return dict(gains=list(gains), source=source, axes='legacy' if legacy else 'fixed', id=case['id'], condition=case['condition'], outcome=result['outcome'],
                progress=result['forward_progress_m'], lateral=result['lateral_displacement_m'],
                seconds=time.monotonic()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gains', default='0:0,0.15:0.15,0.3:0.3,-0.15:-0.15,-0.3:-0.3,0:0:0.1,0:0:-0.1,0.15:0.15:0.1',
                   help='k_forward:k_lateral[:k_time[:k_rate[:tau]]] list')
    p.add_argument('--sources', default='pelvis', help="comma list: pelvis, com, head, sway:<a>")
    p.add_argument('--conditions', default='wind,lateral,back')
    p.add_argument('--pairs', type=int, default=10, help='use pairs below this number')
    p.add_argument('--pair-start', type=int, default=0, help='first pair to use (30 and up: fresh pairs for a confirmation)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--legacy-axes', action='store_true',
                   help='pre-27-Nov axis use (k_forward on the lateral chart axis, k_time/k_rate on lateral '
                        'velocity), to rerun earlier sweeps; output tags get a legacy- prefix')
    a = p.parse_args()
    cases = json.loads(CASES.read_text())['cases']
    chosen = []
    for c in cases:
        if c['condition'] in a.conditions.split(',') and a.pair_start <= c['pair'] < a.pairs:
            c = dict(c, source_seed=c['source_seed']-30, id='train-'+c['id'])
            assert 10 <= c['source_seed'] < 40
            chosen.append(c)
    gains = [tuple(float(x) for x in g.split(':')) for g in a.gains.split(',')]
    log = (a.out/'rows.jsonl')
    if log.exists() and any('axes' not in json.loads(l) for l in log.open() if l.strip()):
        # Pre-fix rows carry no axes field and their case folders no legacy- prefix:
        # a resume here would skip those cases and summarise old-axis results as fixed.
        raise SystemExit(f'{log} holds pre-27-Nov rows without an axes field; use a fresh --out')
    jobs = []
    for source in a.sources.split(','):
        for g in gains:
            for c in chosen:
                tag = (('legacy-' if a.legacy_axes else '')+('' if source == 'pelvis' else source.replace(':', '')+'-')
                       +'k'+'_'.join(gain_tag(x) for x in g))
                folder = a.out/tag/c['id']
                if not folder.exists():
                    jobs.append((g, source, c, str(folder), a.legacy_axes))
    # Group by gain so each worker rebuilds its world rarely.
    a.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context('spawn').Pool(a.workers, initializer=init) as pool, log.open('a') as f:
        for r in pool.imap_unordered(run, jobs, chunksize=4):
            f.write(json.dumps(r)+'\n'); f.flush()
    rows = [json.loads(l) for l in log.open()]
    summary = {}
    for r in rows:
        k = (('legacy ' if r.get('axes') == 'legacy' else '')+r.get('source', 'pelvis')+' '
             +':'.join(gain_tag(x) for x in r['gains']))
        s = summary.setdefault(k, {}).setdefault(r['condition'], dict(n=0, survivors=0, time=0.))
        s['n'] += 1; s['survivors'] += not r['outcome']['event']; s['time'] += r['outcome']['time']
    for k in summary:
        for c in summary[k]:
            s = summary[k][c]; s['mean_time'] = round(s.pop('time')/s['n'], 2)
    (a.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
