"""Extra review metrics from a run's cases/*/metrics.json (record_case output, any matrix version).

- falls by first-pulse impulse bin per condition (lateral, back; mixed with its own bins);
  the impulse is the first pulse's NOMINAL impulse |force|*duration_ticks*DT from the declared case,
  so a case sits in the same bin in every run (the applied impulse is cut short by a fall during the
  pulse, which would make the bin depend on the outcome); cut-short first pulses are counted,
- mixed first-pulse survival: a case fails the first pulse when its event (fall or invalid) comes
  before the second pulse's onset; censored at that onset (a later fall is not counted),
- fall time after the onset of the last pulse begun before the fall (median, quartiles), per condition;
  events before the first pulse's onset have no such onset and are counted on their own.
A "fall" here is an outcome event (physical fall or invalid trial, as failure_outcome); invalid trials
are also counted on their own.
Run: python -m scripts.review_extra_metrics RUN_DIR [--json OUT]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DT = .02
BINS = dict(lateral=(0, 5, 10, 15, 20, 30), back=(0, 30, 45, 60, 75, 110), mixed=(0, 15, 30, 60, 90, 150))


def load(run):
    run = Path(run)
    folder = run/'cases' if (run/'cases').is_dir() else run
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob('*/metrics.json'))]
    if not rows:
        raise SystemExit(f'no */metrics.json under {folder}')
    return rows


def label(edges, i):
    return f'{edges[i]}-{edges[i+1]}' if i+1 < len(edges) else f'>={edges[-1]}'


def nominal_impulse(d):
    p = d['case']['pulses'][0]
    return float(np.linalg.norm(p['force']))*p['duration_ticks']*DT


def bin_key(edges, J):
    """Half-open [lo, hi) bins; J >= the last edge goes to a '>=' bin."""
    return label(edges, min(max(int(np.searchsorted(edges, J, side='right'))-1, 0), len(edges)-1))


def cut_short(rows):
    """First pulses whose applied impulse fell short of the nominal one (a fall during the pulse)."""
    return sum(float(np.linalg.norm(d['pulses'][0]['applied_impulse_Ns'])) < nominal_impulse(d)-1e-6 for d in rows)


def by_bin(rows, edges):
    out = {label(edges, i): dict(n=0, events=0) for i in range(len(edges)-1)}
    for d in rows:
        key = bin_key(edges, nominal_impulse(d))
        out.setdefault(key, dict(n=0, events=0))
        out[key]['n'] += 1
        out[key]['events'] += bool(d['outcome']['event'])
    return {k: v for k, v in out.items() if v['n'] or not k.startswith('>=')}


def first_pulse_mixed(rows, edges):
    """Event before the second pulse's onset = the first pulse failed; otherwise censored at that onset."""
    def failed(d):
        onset = d['case']['pulses'][1]['start_tick']*DT
        return bool(d['outcome']['event']) and d['outcome']['time'] < onset-1e-9
    out = dict(n=len(rows), first_pulse_events=sum(failed(d) for d in rows),
               by_bin={label(edges, i): dict(n=0, first_pulse_events=0) for i in range(len(edges)-1)}, by_direction={})
    for d in rows:
        f = d['case']['pulses'][0]['force']
        ang = np.degrees(np.arctan2(f[1], f[0]))  # force direction in world axes (the back push is +x)
        direction = '+x' if -45 <= ang < 45 else '+y' if 45 <= ang < 135 else '-y' if -135 <= ang < -45 else '-x'
        for table, key in ((out['by_bin'], bin_key(edges, nominal_impulse(d))), (out['by_direction'], direction)):
            table.setdefault(key, dict(n=0, first_pulse_events=0))
            table[key]['n'] += 1
            table[key]['first_pulse_events'] += failed(d)
    times = [d['outcome']['time']-d['case']['pulses'][0]['start_tick']*DT for d in rows if failed(d)]
    out['fall_after_first_onset_s'] = quantiles(times)
    return out


def quantiles(x):
    if not x:
        return None
    q = np.quantile(x, [.25, .5, .75])
    return dict(n=len(x), q25=round(float(q[0]), 3), median=round(float(q[1]), 3), q75=round(float(q[2]), 3))


def after_last_onset(rows):
    """(quantiles of event time minus the last onset at or before it, events before the first onset)."""
    times, before = [], 0
    for d in rows:
        if not d['outcome']['event']:
            continue
        t = d['outcome']['time']
        onsets = [p['start_tick']*DT for p in d['case']['pulses'] if p['start_tick']*DT <= t+1e-9]
        if onsets:
            times.append(t-max(onsets))
        else:
            before += 1
    return quantiles(times), before


def analyse(rows):
    out = {}
    for c in sorted({d['case']['condition'] for d in rows}):
        rs = [d for d in rows if d['case']['condition'] == c]
        s = dict(n=len(rs), events=sum(bool(d['outcome']['event']) for d in rs),
                 invalid=sum(d['outcome']['reason'] == 'invalid' for d in rs),
                 fall_time_s=quantiles([d['outcome']['time'] for d in rs if d['outcome']['event']]))
        if c in ('lateral', 'back', 'mixed'):
            s['by_first_pulse_impulse_Ns'] = by_bin(rs, BINS[c])
            s['first_pulse_cut_short'] = cut_short(rs)
            s['fall_after_last_onset_s'], s['events_before_first_onset'] = after_last_onset(rs)
        if c == 'mixed':
            s['first_pulse'] = first_pulse_mixed(rs, BINS[c])
        out[c] = s
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path, help='run folder (with cases/) or its cases/ folder')
    p.add_argument('--json', type=Path, default=None, help='write the result here')
    a = p.parse_args()
    result = dict(run=str(a.run), metrics=analyse(load(a.run)))
    text = json.dumps(result, indent=1)
    if a.json:
        a.json.write_text(text+'\n')
    for c, s in result['metrics'].items():
        line = f"{c:8s} n={s['n']:3d} events={s['events']:3d} invalid={s['invalid']}"
        if 'by_first_pulse_impulse_Ns' in s:
            line += '  ' + ' '.join(f"{k}:{v['events']}/{v['n']}" for k, v in s['by_first_pulse_impulse_Ns'].items())
            line += f"  (nominal-impulse bins; first pulse cut short {s['first_pulse_cut_short']}, " \
                    f"events before first onset {s['events_before_first_onset']})"
        print(line)
        if 'first_pulse' in s:
            f = s['first_pulse']
            print(f"         first pulse: {f['first_pulse_events']}/{f['n']} fail before 2nd onset; by bin "
                  + ' '.join(f"{k}:{v['first_pulse_events']}/{v['n']}" for k, v in f['by_bin'].items())
                  + '; by direction ' + ' '.join(f"{k}:{v['first_pulse_events']}/{v['n']}" for k, v in sorted(f['by_direction'].items())))
        if s.get('fall_after_last_onset_s'):
            q = s['fall_after_last_onset_s']
            print(f"         fall after last onset: median {q['median']} s (q25 {q['q25']}, q75 {q['q75']}, n {q['n']})")
    if not a.json:
        print(text)


if __name__ == '__main__':
    main()
