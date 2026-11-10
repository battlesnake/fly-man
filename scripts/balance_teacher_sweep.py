"""Feasibility sweep: phase-resynchronised teacher plus a capture-point style
balance offset, on TRAINING-source mirrors of the development disturbances.

Human walkers stabilise mainly by foot placement driven by the extrapolated
centre of mass (Hof 2005): excess velocity moves the next support in that
direction. The resync teacher anchors its horizontal position to the reference,
so it never sees drift. Here the anchored position is offset by
  delta = k * (v_body - v_reference)      (source-frame horizontal axes 0, 2)
so a velocity error appears to the tracking teacher as a position error it
corrects by stepping. Optionally the rhythm also adapts: the reference phase is
led by k_time * forward velocity error (clipped to +-0.1 s), or, more gently,
the step rate is modulated: a leaky phase lead with d(lead)/dt = k_rate * error
- lead / 1 s (clipped to +-0.15 s), as humans quicken or delay steps while
recovering. k has units of seconds (a capture-point time constant is
sqrt(h/g) ~ 0.3 s). Labels-only expert: the student still learns all muscle
commands through the fly graph.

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
        extra = np.zeros(2)  # additional (forward, lateral) offset in m, for searched rescues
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
            """(forward, lateral) velocity of the chosen source minus the pelvis,
            in the scalar chart's horizontal axes (0, 2)."""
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
            base = self.base
            self.adapter.coordinates(self.data.qpos, self.data.qvel, self.adapter.current)
            phase, cost = self.estimator.update(self.adapter.current.qpos.copy(), self.adapter.current.qvel.copy())
            virtual = self.estimator.period + phase
            if k_time:
                # Step-timing adaptation: lead (or lag) the reference rhythm in
                # proportion to forward velocity error, so excess forward momentum
                # brings the next step sooner. The estimator still tracks the body.
                here0, _, _ = base.trajectory.query_batch(np.array([virtual, virtual+base.dt]), self.trajectory)
                v_ref = (here0[1, 0]-here0[0, 0])/base.dt
                virtual += float(np.clip(k_time*(self.adapter.current.qvel[0]-v_ref), -.1, .1))
            if k_rate:
                # Gentle rhythm adaptation: the step rate, not the phase, responds to
                # forward velocity error. A leaky integrator (time constant 1 s) builds
                # a phase lead while the body is pitched forward/fast and lets it decay
                # once recovered; no phase jumps.
                here0, _, _ = base.trajectory.query_batch(np.array([virtual, virtual+base.dt]), self.trajectory)
                v_ref = (here0[1, 0]-here0[0, 0])/base.dt
                rate = k_rate*(self.adapter.current.qvel[0]-v_ref)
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
            raw[s.start+0] = here[0, 0]+k_forward*error[0]+self.extra[0]
            raw[s.start+2] = here[0, 2]+k_lateral*error[1]+self.extra[1]
            framed, _, _ = self.frame.transform(raw, base, reference_time=virtual+base.dt)
            with torch.inference_mode():
                action, _ = self.teacher.predict(self.normalization.normalize_obs(framed), deterministic=True)
            self.teacher_calls += 1
            self.phase_log.append((float(self.data.time-self.rollout_start), phase, cost))
            return action
    return BalanceTeacherWorld()


def init():
    import torch
    torch.set_num_threads(1)


def run(job):
    from human_fly.common_teacher_review import record_teacher_case
    gains, source, case, folder = job
    if 'world' not in _W:
        _W['world'] = make_world()
    g = tuple(gains)+(0.,)*(5-len(gains))
    _W['world'].gains, _W['world'].tau, _W['world'].velocity_source = g[:4], g[4], source
    started = time.monotonic()
    result = record_teacher_case(_W['world'], case, folder)
    return dict(gains=list(gains), source=source, id=case['id'], condition=case['condition'], outcome=result['outcome'],
                progress=result['forward_progress_m'], lateral=result['lateral_displacement_m'],
                seconds=time.monotonic()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gains', default='0:0,0.15:0.15,0.3:0.3,-0.15:-0.15,-0.3:-0.3,0:0:0.1,0:0:-0.1,0.15:0.15:0.1',
                   help='k_forward:k_lateral[:k_time[:k_rate[:tau]]] list')
    p.add_argument('--sources', default='pelvis', help="comma list: pelvis, com, head, sway:<a>")
    p.add_argument('--conditions', default='wind,lateral,back')
    p.add_argument('--pairs', type=int, default=10)
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    cases = json.loads(CASES.read_text())['cases']
    chosen = []
    for c in cases:
        if c['condition'] in a.conditions.split(',') and c['pair'] < a.pairs:
            c = dict(c, source_seed=c['source_seed']-30, id='train-'+c['id'])
            assert 10 <= c['source_seed'] < 40
            chosen.append(c)
    gains = [tuple(float(x) for x in g.split(':')) for g in a.gains.split(',')]
    jobs = []
    for source in a.sources.split(','):
        for g in gains:
            for c in chosen:
                tag = ('' if source == 'pelvis' else source.replace(':', '')+'-')+'k'+'_'.join(f'{x:+.2f}' for x in g)
                folder = a.out/tag/c['id']
                if not folder.exists():
                    jobs.append((g, source, c, str(folder)))
    # Group by gain so each worker rebuilds its world rarely.
    log = (a.out/'rows.jsonl')
    a.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context('spawn').Pool(a.workers, initializer=init) as pool, log.open('a') as f:
        for r in pool.imap_unordered(run, jobs, chunksize=4):
            f.write(json.dumps(r)+'\n'); f.flush()
    rows = [json.loads(l) for l in log.open()]
    summary = {}
    for r in rows:
        k = r.get('source', 'pelvis')+' '+':'.join(f'{x:+.2f}' for x in r['gains'])
        s = summary.setdefault(k, {}).setdefault(r['condition'], dict(n=0, survivors=0, time=0.))
        s['n'] += 1; s['survivors'] += not r['outcome']['event']; s['time'] += r['outcome']['time']
    for k in summary:
        for c in summary[k]:
            s = summary[k][c]; s['mean_time'] = round(s.pop('time')/s['n'], 2)
    (a.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
