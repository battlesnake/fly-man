"""Evaluate a T1 motion-tracker save (ReferenceStudent: graph-bal2x plus ref_encoder)
on the 500-case common native review matrix, from the matrix's own source states,
scored by the unchanged review recorder (common_native_review.record_case), so the
rows pair case by case with artifacts/claude/eval/graph-bal2x-full/report.json
(scripts/eval_student.py).

Reference: teacher_walk of an evaluation-only clip bank long enough for 30 s plus the
75-tick fall tail (build_clip_bank --clips teacher_walk --walk-cycles 35). A source
state (seed, index) lines up with walk frame index + round(initial_reference/0.02).
Reference features and the velocity gate follow eval_tracker.py exactly (error mode,
gate on the ungated first-future-frame velocity error, minimum over the last HOLD
values including the current tick, reset per case).

--tracker zero is graph-bal2x through the same adapter (zero reference weights, never
gated); it must reproduce graph-bal2x-full.
"""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from scripts.eval_student import CASES, load_student, summarize

DT = .02
INIT = 'artifacts/claude/bc/graph-bal2x/checkpoint.pt'
BANK = Path('/home/mark/tmp/human-fly/claude/clip-bank/walk35.npz')
BASELINE = Path('artifacts/claude/eval/graph-bal2x-full/report.json')
_W = {}


def gate_step(x, history, cfg):
    """One tick of the velocity gate. x: norm of the ungated reference's columns 51:54;
    history: tuple of this episode's previous gate values (empty at the episode start).
    Returns (gate, new history). Same rule as eval_tracker.gate and gpu_tracker Env.obs."""
    g = float(np.clip((cfg['hi']-x)/(cfg['hi']-cfg['lo']), 0., 1.))
    history = (history+(g,))[-max(cfg['hold'], 1):]
    return min(history), history


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve(tracker, init=None, vel_gate=None, no_saved_gate=False, obs_clamp=None):
    """Run settings from the save: (init checkpoint, obs_clamp, error mode, gate cfg or None, gate source).
    obs_clamp: the zero tracker's input clip (None: 10); for a save it must be None or equal the save's."""
    cli = None
    if vel_gate:
        lo, hi, hold = vel_gate.split(',')
        assert hold.isdigit(), vel_gate
        cli = dict(lo=float(lo), hi=float(hi), hold=int(hold))
    if tracker == 'zero':
        if cli:
            raise ValueError('the zero tracker is never gated (eval_tracker gates only a loaded save)')
        return init or INIT, float(10. if obs_clamp is None else obs_clamp), False, None, 'zero tracker: never gated'
    saved = torch.load(tracker, map_location='cpu', weights_only=False)
    if init and saved.get('init') and init != saved['init']:
        raise ValueError(f'--init {init} differs from the save\'s init {saved["init"]}')
    clamp = float(saved.get('obs_clamp', 10.))
    if obs_clamp is not None and float(obs_clamp) != clamp:
        raise ValueError(f'--obs-clamp {obs_clamp} differs from the save\'s obs_clamp {clamp} (a save uses its own)')
    saved_gate = None if no_saved_gate else saved.get('vel_gate')
    if cli and saved_gate and cli != saved_gate:
        raise ValueError(f'--vel-gate {cli} differs from the save\'s gate {saved_gate} (use --no-saved-gate to replace it)')
    gate = cli or saved_gate
    if cli:
        source = '--vel-gate' + (' (equals the save\'s)' if saved_gate else ' (the save has none)' if not saved.get('vel_gate')
                                 else ' (replaces the save\'s, --no-saved-gate)')
    elif saved_gate:
        source = 'the save\'s vel_gate'
    else:
        source = ('UNGATED: --no-saved-gate drops the save\'s vel_gate' if saved.get('vel_gate')
                  else 'UNGATED: the save has no vel_gate and no --vel-gate was given (gated K 1581 is evaluated with 0.6,1.0,100)')
    error_mode = saved.get('ref_mode', 'absolute') == 'error'
    if gate:
        assert gate['hold'] >= 1 and gate['hi'] > gate['lo'], gate
        assert error_mode, 'the velocity gate acts on error-mode reference features'
    return saved.get('init') or init or INIT, clamp, error_mode, gate, source


class TrackerActor:
    """record_case actor: step(raw, hidden) with hidden = (first walk frame, tick, gate history),
    None at each new case. Reads the world's current state for the reference features."""

    def __init__(self, world, tracker, tables, walk, floor, error_mode, gate=None, start_frame=None, trace=False,
                 horizon_ticks=1500):
        from human_fly.reference_features import FUTURE
        student = tracker.student
        core = student.core
        if any(getattr(core, k, None) is not None for k in ('impact_decoder', 'stability_decoder', 'coordinate_decoder')):
            raise ValueError('pre_tanh equals the review actor only for a graph student with its base decoder alone')
        self.world, self.tracker, self.tables, self.walk, self.floor = world, tracker, tables, walk, floor
        self.error_mode, self.gate, self.start_frame, self.horizon_ticks = error_mode, gate, start_frame, horizon_ticks
        self.gi = student.group_index
        self.future = torch.tensor(FUTURE)
        self.trace = [] if trace else None

    def first_frame(self):
        from human_fly.common_evaluation import FALL_TAIL
        w = self.world
        f0 = self.start_frame if self.start_frame is not None else (
            self.walk[0]+int(w.source_index)+int(round(w.initial_reference/DT)))
        last = f0+self.horizon_ticks+FALL_TAIL-1+int(self.future.max())
        if not (self.walk[0] <= f0 and last < self.walk[1]):
            raise ValueError(f'reference rows {f0}..{last} leave the bank\'s teacher_walk {self.walk}: build a longer bank')
        return f0

    def step(self, raw, hidden):
        from human_fly.reference_features import POSE, imitation_reward, policy_features, pose
        w, T = self.world, self.tables
        use_temporal = getattr(self.tracker.student, 'temporal_mode', None) == 'causal_delta_v1'
        if hidden is None:
            hidden = (self.first_frame(), 0, (), None) if use_temporal else (self.first_frame(), 0, ())
            if self.trace is not None:
                self.trace.clear()
        if use_temporal:
            f0, t, history, actor_mem = hidden
        else:
            f0, t, history = hidden
            actor_mem = None
        tick = round((w.data.time-w.rollout_start)/DT)
        if tick != t:
            raise AssertionError(f'actor tick {t} differs from the world\'s {tick}')
        markers = torch.tensor(w.view.xpos[w.marker_ids][None])
        yaw, now = pose(markers, torch.tensor(w.view.xmat[w.pelvis_id][None]), torch.tensor(w.data.qvel[None, :3]), self.floor)
        rows = (f0+t+self.future)[None]
        if not (self.walk[0] <= int(rows.min()) and int(rows.max()) < self.walk[1]):
            raise AssertionError(f'reference rows {rows.tolist()} outside teacher_walk {self.walk}')
        joints = torch.tensor(w.data.qpos[None, 7:]).float()
        if self.error_mode:
            ref = policy_features(T['pose'], T['yaw'], T['joints'], rows, yaw.float(), now.float(), joints)
        else:
            ref = policy_features(T['pose'], T['yaw'], T['joints'], rows, yaw.float())
        signal, g = float(ref[0, 51:54].norm()), 1.
        if self.gate:  # eval_tracker.py:150,153 (gain 1, nothing zeroed)
            g, history = gate_step(signal, history, self.gate)
            tr = self.tracker
            ref = (ref-tr.ref_mean)/tr.ref_scale*g*tr.ref_scale+tr.ref_mean
        if use_temporal:
            from human_fly.common_students import causal_delta_step
            d_feat, next_mem = causal_delta_step(self.tracker.student.normalize(raw), actor_mem)
            u = self.tracker.pre_tanh(raw, ref, temporal=d_feat)
        else:
            u = self.tracker.pre_tanh(raw, ref)
            next_mem = None
        if self.trace is not None:
            err = None
            if t:  # = eval_tracker's errs[t-1]: the state after the previous step against frame f0+t
                _, _, e = imitation_reward(now.float(), joints, T['pose'][f0+t][None], T['joints'][f0+t][None], torch.tensor([False]))
                err = float(e[0])
            self.trace.append(dict(t=t, signal=signal, gate=g, vel=float(ref[0, 51:54].norm()), height=float(ref[0, 54].abs()),
                                   joints=float(ref[0, 4*(POSE+2):].norm()), markers=float(ref[0, :51].norm()), err=err))
        next_hidden = (f0, t+1, history, next_mem) if use_temporal else (f0, t+1, history)
        return torch.tanh(u)[:, self.gi], next_hidden


def bank_start_world(bank):
    """Debug only: ReviewWorld whose set_case starts at the bank's walk frame (eval_tracker.py:128-136)
    instead of the case's source state; the case's force schedule is kept."""
    import mujoco
    from human_fly.common_evaluation import schedule
    from human_fly.common_native_review import ReviewWorld
    from human_fly.free_teacher import Measurement

    class BankStartWorld(ReviewWorld):
        def set_case(self, case):
            self.scheduled_force, self.scheduled_bodies = schedule(case)
            mujoco.mj_resetData(self.model, self.data)
            f = bank['frame']
            self.data.qpos[:], self.data.qvel[:], self.data.act[:] = bank['qpos'][f], bank['qvel'][f], bank['act']
            mujoco.mj_forward(self.model, self.data)
            self.measurement = Measurement.capture(self.data, self.key_ids, self.pelvis_id)
            self.origin_time = self.rollout_start = float(self.data.time)
            self.restart_monitor()
    return BankStartWorld()


def init(cfg):
    torch.set_num_threads(cfg['threads'])  # 1 as eval_student.init; another count is a rounding-noise replicate
    from human_fly.common_native_review import ReviewWorld
    from human_fly.reference_features import ReferenceStudent
    z = np.load(cfg['bank'])
    walk = next(r for r in json.loads(str(z['ranges'])) if r['clip'] == 'teacher_walk')
    tables = {k: torch.tensor(z[k]) for k in ('pose', 'yaw', 'joints')}
    student = load_student(cfg['init'], cfg['obs_clamp'])
    tracker = ReferenceStudent(student)
    if cfg['tracker'] != 'zero':
        tracker.load_state_dict(torch.load(cfg['tracker'], map_location='cpu', weights_only=False)['tracker'])
    tracker.eval()
    start = None
    if cfg['debug_bank_frame'] is not None:
        start = walk['start']+cfg['debug_bank_frame']
        world = bank_start_world(dict(frame=start, qpos=z['qpos'], qvel=z['qvel'], act=z['act']))
    else:
        world = ReviewWorld()
    _W['horizon_ticks'], _W['engineering'] = cfg['horizon_ticks'], cfg['engineering']
    _W['world'] = world
    _W['actor'] = TrackerActor(world, tracker, tables, (walk['start'], walk['end']), float(z['floor']), cfg['error_mode'],
                               cfg['gate'], start, cfg['trace'], cfg['horizon_ticks'])


def row_of(d, seconds):
    return dict(id=d['case']['id'], condition=d['case']['condition'], outcome=d['outcome'], invalid=d['invalid'],
                progress=d['forward_progress_m'], lateral=d['lateral_displacement_m'],
                vel_err=d['mean_com_velocity_error_m_s'], seconds=seconds)


def run(args):
    from human_fly.common_native_review import record_case
    case, folder = args
    started = time.monotonic()
    # engineering: a short horizon or a bank start (per-case metrics carry it as well as config.json)
    result = record_case(_W['world'], _W['actor'], case, folder, horizon_ticks=_W['horizon_ticks'], engineering=_W['engineering'])
    if _W['actor'].trace is not None:
        (Path(folder)/'tracker_trace.json').write_text(json.dumps(_W['actor'].trace))
    return row_of(result, time.monotonic()-started)


def select(matrix, conditions, case_ids='', pairs='', split='all', limit=0):
    wanted = conditions.split(',')
    cases = [c for c in matrix if c['condition'] in wanted]
    if case_ids:
        ids = case_ids.split(',')
        missing = set(ids)-{c['id'] for c in cases}
        if missing:
            raise ValueError(f'unknown or excluded case ids {sorted(missing)}')
        cases = [c for c in cases if c['id'] in ids]
    if pairs:
        keep = set()
        for part in pairs.split(','):
            lo, _, hi = part.partition('-')
            keep |= set(range(int(lo), int(hi or lo)+1))
        cases = [c for c in cases if c['pair'] in keep]
    if split != 'all':  # held-out split of the review: pair % 10 >= 2 (eval_student.py:119)
        cases = [c for c in cases if (c['pair'] % 10 >= 2) == (split == 'heldout')]
    if limit:
        cases = [c for k in wanted for c in [c for c in cases if c['condition'] == k][:limit]]
    if not cases:
        raise ValueError('no cases selected')
    return cases


def paired(rows, baseline_report):
    """Per condition and split: fall counts and survival flips against the baseline report's rows,
    plus clustered_summary on the full metrics (paired difference and the tracker alone)."""
    from human_fly.common_evaluation import clustered_summary
    base_rows = {r['id']: r for r in json.loads(Path(baseline_report).read_text())['rows']}
    out = {}
    for c in sorted({r['case']['condition'] for r in rows}):
        for split in ('selection', 'heldout', 'all'):
            rs = [r for r in rows if r['case']['condition'] == c and (split == 'all' or (r['case']['pair'] % 10 >= 2) == (split == 'heldout'))]
            if not rs:
                continue
            missing = [r['case']['id'] for r in rs if r['case']['id'] not in base_rows]
            if missing:
                raise ValueError(f'baseline lacks {missing[:5]}')
            b = [base_rows[r['case']['id']] for r in rs]
            # an event is a physical fall or an invalid trial (failure_outcome); survival flips count events
            ev, bev = [r['outcome']['event'] for r in rs], [x['outcome']['event'] for x in b]
            reasons, base_reasons = [r['outcome']['reason'] for r in rs], [x['outcome']['reason'] for x in b]
            s = dict(n=len(rs), events=sum(ev), baseline_events=sum(bev),
                     falls=reasons.count('physical_fall'), baseline_falls=base_reasons.count('physical_fall'),
                     invalid=reasons.count('invalid'), baseline_invalid=base_reasons.count('invalid'),
                     both_survive=sum(not e and not f for e, f in zip(ev, bev)),
                     tracker_only_survives=sum(not e and f for e, f in zip(ev, bev)),
                     baseline_only_survives=sum(e and not f for e, f in zip(ev, bev)),
                     mean_time_difference=float(np.mean([r['outcome']['time']-x['outcome']['time'] for r, x in zip(rs, b)])))
            base_dir = Path(baseline_report).parent/'cases'
            ref = [json.loads((base_dir/r['case']['id']/'metrics.json').read_text()) for r in rs]
            s['clustered'] = clustered_summary(rs)
            s['clustered_paired'] = clustered_summary(rs, reference=ref)
            out[f'{c}/{split}'] = s
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tracker', required=True, help='tracker-*.pt or "zero"')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bank', type=Path, default=BANK)
    p.add_argument('--cases', type=Path, default=CASES)
    p.add_argument('--conditions', default='calm,wind,lateral,back,mixed')
    p.add_argument('--case-ids', default='', help='comma list of case ids')
    p.add_argument('--pairs', default='', help='pair numbers, e.g. 0-9,35')
    p.add_argument('--split', default='all', choices=('all', 'selection', 'heldout'), help='review split: held-out is pair %% 10 >= 2')
    p.add_argument('--limit', type=int, default=0, help='first N selected cases per condition')
    p.add_argument('--workers', type=int, default=2, help='0: run in this process')
    p.add_argument('--init', default=None, help=f'student under the tracker (default: the save\'s init, else {INIT})')
    p.add_argument('--obs-clamp', type=float, default=None,
                   help='zero tracker only (default 10); a save uses its own obs_clamp and refuses a different value')
    p.add_argument('--threads', type=int, default=1,
                   help='torch threads per process (1 as eval_student; 4 gives a rounding-noise replicate of the same run)')
    p.add_argument('--no-saved-gate', action='store_true', help='ignore the vel_gate stored in the save')
    p.add_argument('--vel-gate', default='', help='LO,HI,HOLD velocity gate for a save without one (K 1581: 0.6,1.0,100)')
    p.add_argument('--compare', type=Path, default=None, help=f'baseline report.json to pair against (e.g. {BASELINE})')
    p.add_argument('--max-ticks', type=int, default=None, help='test only: engineering horizon in ticks (record_case engineering=True)')
    p.add_argument('--debug-bank-frame', type=int, default=None,
                   help='test only: start every case at this teacher_walk frame of the bank (eval_tracker parity), not its source state')
    p.add_argument('--trace', action='store_true', help='test only: per-tick reference norms, gate and marker error to tracker_trace.json')
    p.add_argument('--open-heldout', action='store_true',
                   help='v2 matrix only: allow the held-out 80 cases (a finalist look; record it in the docs)')
    a = p.parse_args()
    if 'review-v2' in str(a.cases) and a.split != 'selection' and not a.open_heldout:
        p.error('the v2 review matrix keeps its held-out cases unopened: use --split selection, or --open-heldout for a finalist look')
    from human_fly.common_evaluation import HORIZON
    init_path, obs_clamp, error_mode, gate, gate_source = resolve(a.tracker, a.init, a.vel_gate, a.no_saved_gate, a.obs_clamp)
    assert a.threads >= 1, a.threads
    cfg = dict(tracker=a.tracker, tracker_sha256=None if a.tracker == 'zero' else sha256(a.tracker),
               init=init_path, init_sha256=sha256(init_path), bank=str(a.bank), bank_sha256=sha256(a.bank),
               cases=str(a.cases), cases_sha256=sha256(a.cases), obs_clamp=obs_clamp, error_mode=error_mode, gate=gate,
               horizon_ticks=a.max_ticks or HORIZON, debug_bank_frame=a.debug_bank_frame, trace=a.trace, threads=a.threads)
    # --trace only reads state, so it does not make a run engineering
    cfg['engineering'] = cfg['horizon_ticks'] != HORIZON or a.debug_bank_frame is not None
    if a.compare and cfg['engineering']:
        raise ValueError('--compare needs a review run: an engineering run (--max-ticks or --debug-bank-frame) '
                         'does not pair with the baseline\'s 30 s rows')
    print(json.dumps(dict(config=cfg, gate_source=gate_source)), flush=True)
    if gate_source.startswith('UNGATED'):
        print(f'warning: {gate_source}', flush=True)
    cases = select(json.loads(a.cases.read_text())['cases'], a.conditions, a.case_ids, a.pairs, a.split, a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    lock = open(a.out/'.lock', 'w')  # held until exit (the kernel releases it if the run dies)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another run holds {a.out}/.lock: wait for it (aira confine --list) or use a new --out') from None
    stamp = a.out/'config.json'
    if stamp.exists() and json.loads(stamp.read_text()) != cfg:
        raise ValueError(f'{stamp} holds a different configuration: use a new --out')
    stamp.write_text(json.dumps(cfg, indent=1))
    jobs = []
    for c in cases:
        folder = a.out/'cases'/c['id']
        if (folder/'metrics.json').exists():
            continue
        if folder.exists():  # an interrupted case: record_case refuses an existing folder
            shutil.rmtree(folder)
        jobs.append((c, folder))
    rows, started = [], time.monotonic()

    def done(r):
        rows.append(r)
        print(json.dumps(dict(done=len(rows), of=len(jobs), id=r['id'], t=r['outcome']['time'], event=r['outcome']['event'],
                              seconds=round(r['seconds'], 1), wall=round(time.monotonic()-started, 1))), flush=True)
    if a.workers and jobs:
        with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(cfg,)) as pool:
            for r in pool.imap_unordered(run, jobs):
                done(r)
    elif jobs:
        init(cfg)
        for j in jobs:
            done(run(j))
    fresh = {r['id'] for r in rows}
    metrics = []
    for c in cases:
        d = json.loads((a.out/'cases'/c['id']/'metrics.json').read_text())
        metrics.append(d)
        if c['id'] not in fresh:
            rows.append(row_of(d, d['elapsed_seconds']))
    report = dict(tracker=a.tracker, config=cfg, rows=sorted(rows, key=lambda r: r['id']), summary=summarize(rows),
                  wall_seconds=time.monotonic()-started)
    if a.compare:
        report['paired'] = paired(metrics, a.compare)
    (a.out/'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['summary'], indent=1))
    if a.compare:
        print(json.dumps({k: {x: v[x] for x in ('n', 'events', 'baseline_events', 'falls', 'invalid', 'baseline_invalid',
                                                 'tracker_only_survives', 'baseline_only_survives', 'mean_time_difference')}
                          for k, v in report['paired'].items()}, indent=1))


if __name__ == '__main__':
    main()
