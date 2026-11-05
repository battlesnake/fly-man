"""Read-only contact timing and transient responses from completed authority branches."""
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.stage0 import sha256

ROOT = Path('artifacts/verification/coordinate-authority-20261104')


def sustained_load(times, loads, threshold, dwell=.08):
    """First observed load bout; left/right censoring remains explicit."""
    if loads[0] >= threshold:
        return {'time': None, 'status': 'already_loaded_at_start'}
    start = None
    for t, load in zip(times, loads):
        if load < threshold:
            start = None
        else:
            if start is None:
                start = float(t)
            if t - start >= dwell - 1e-9:
                return {'time': start, 'status': 'observed_sustained_load'}
    return {'time': None, 'status': 'not_observed_within_window'}


def check_timing():
    t = np.arange(11) * .02
    assert sustained_load(t, [0]*3+[60]*8, 59)['time'] == .06
    assert sustained_load(t, [60]*11, 59)['status'] == 'already_loaded_at_start'
    assert sustained_load(t, [0]*7+[60]*4, 59)['time'] is None
    assert sustained_load(t, [0,60,60,0,60,60,60,60,60,60,60], 59)['time'] == .08


def main():
    check_timing()
    source = json.loads((ROOT/'report.json').read_text())
    assert source['completed'] and source['branches'] == 205
    rows = [r for r in source['rows'] if r['variant'] != 'zero-repeat']
    out = ROOT/'contact-review';out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/'source.py')
    index = {(r['template'], r['variant']): r for r in rows}
    templates = list(dict.fromkeys(r['template'] for r in rows))
    variants = list(dict.fromkeys(r['variant'] for r in rows))
    summaries = []; plot_files = []; asymmetry = {5: [], 10: [], 20: []}
    hashes = {}
    for template in templates:
        measurements = {}
        for name in variants:
            row = index[template, name]
            path = Path(row['path'])
            assert sha256(path/'traces.npz') == row['trace_sha256']
            frames = json.loads((path/'measurements.json').read_text())
            with np.load(path/'traces.npz') as traces:
                np.testing.assert_allclose([f['time'] for f in frames], traces['state_time'], rtol=0, atol=0)
            assert len(frames) == 21 and row['physical_fall'] is None
            for sample, frame in row['samples'].items():
                assert frames[int(sample)] == frame
            hashes[str(path/'measurements.json')] = sha256(path/'measurements.json')
            measurements[name] = frames
        base = measurements['zero']; times = np.arange(21)*.02
        threshold = base[0]['aligned_balance']['targets']['mass_kg'] * 9.81 * .1
        for side in ('r','l'):
            def values(frames, key):
                return np.asarray([f['feet'][side][key] for f in frames])
            loads0 = values(base, 'total_normal_load_newtons')
            clearance0 = values(base, 'toe_clearance_m')
            footgap0 = np.minimum(clearance0, values(base, 'heel_clearance_m'))
            load0 = sustained_load(times, loads0, threshold)
            for name in variants[1:]:
                frames = measurements[name]
                load = sustained_load(times, values(frames, 'total_normal_load_newtons'), threshold)
                clearance = values(frames, 'toe_clearance_m')
                footgap = np.minimum(clearance, values(frames, 'heel_clearance_m'))
                shift = load['time']-load0['time'] if load['time'] is not None and load0['time'] is not None else None
                summaries.append({'template': template, 'side': side, 'variant': name,
                    'threshold_newtons': threshold, 'baseline_load': load0, 'intervention_load': load,
                    'sustained_load_start_shift_seconds': shift,
                    'minimum_toe_gap_change_cm': float(100*np.min(clearance-clearance0)),
                    'maximum_toe_gap_change_cm': float(100*np.max(clearance-clearance0)),
                    'peak_minimum_foot_gap_change_cm': float(100*(np.max(footgap)-np.max(footgap0))),
                    'final_toe_gap_change_cm': float(100*(clearance[-1]-clearance0[-1])),
                    'minimum_recorded_toe_gap_cm': float(100*clearance.min()),
                    'initially_below_load_threshold': bool(loads0[0]<threshold)})
            # Finite paired responses, not infinitesimal derivatives or a dynamics model.
            for mode in range(8):
                plus = values(measurements[f'mode-{mode}-plus'], 'toe_relative_com_m')
                minus = values(measurements[f'mode-{mode}-minus'], 'toe_relative_com_m')
                zero = values(base, 'toe_relative_com_m')
                for sample in asymmetry:
                    a, b = plus[sample]-zero[sample], minus[sample]-zero[sample]
                    scale = np.linalg.norm(a)+np.linalg.norm(b)
                    if scale >= .002: # exclude pairs with less than 2 mm total response
                        asymmetry[sample].append(float(np.linalg.norm(a+b)/scale))
        side = min(('r','l'),key=lambda s:base[0]['feet'][s]['total_normal_load_newtons'])
        fig, axes = plt.subplots(2,3,figsize=(16,8),layout='constrained')
        for name in variants[1:]+['zero']:
            f = measurements[name]; feet = [r['feet'][side] for r in f]
            is_zero = name=='zero';color='black' if is_zero else '#5588aa'
            style={'color':color,'alpha':1 if is_zero else .32,'linewidth':2.5 if is_zero else .8}
            curves=[100*np.asarray([min(x['toe_clearance_m'],x['heel_clearance_m']) for x in feet]),
                100*np.asarray([x['toe_relative_com_m'][0] for x in feet]),
                100*np.asarray([x['toe_relative_com_m'][1] for x in feet]),
                np.asarray([x['total_normal_load_newtons'] for x in feet])/threshold*10,
                [r['velocity_error_mps'] for r in f], [r['angular_momentum_magnitude'] for r in f]]
            for ax,y in zip(axes.flat,curves):ax.plot(times,y,**style)
        titles=['Lowest toe/heel gap (cm)','Toe forward relative to COM (cm)',
                'Toe lateral relative to COM (cm)','Foot normal load (% body weight)',
                'Horizontal COM velocity error (m/s)','Net angular momentum magnitude (kg m²/s)']
        for ax,title in zip(axes.flat,titles):ax.set(title=title,xlabel='Seconds after takeover');ax.grid(alpha=.2)
        axes[1,0].axhline(10,color='#b74924',linestyle='--',linewidth=1)
        fig.suptitle(f'{template} · initially less-loaded foot {side.upper()}\nBlack: zero correction; blue: all 16 interventions. Contact loads lag kinematics by 2 ms.')
        name=template+'.png';fig.savefig(out/name,dpi=120);plt.close(fig);plot_files.append(name)
    observed=[r for r in summaries if r['sustained_load_start_shift_seconds'] is not None]
    shifts=np.asarray([r['sustained_load_start_shift_seconds'] for r in observed])
    report={'completed':True,'source_report_sha256':sha256(ROOT/'report.json'),'rows':summaries,
        'timing_implementation_checks_passed':True,'measurement_sha256':hashes,
        'criteria':{'load_fraction_body_weight':.1,'continuous_load_seconds':.08,'sample_seconds':.02},
        'matched_observed_load_bouts':len(observed),
        'earlier_at_least_one_sample':int(np.sum(shifts<=-.02+1e-9)),
        'later_at_least_one_sample':int(np.sum(shifts>=.02-1e-9)),
        'same_sample':int(np.sum(np.abs(shifts)<1e-9)),
        'load_start_shift_range_seconds':[float(shifts.min()),float(shifts.max())] if len(shifts) else None,
        'finite_response_asymmetry':{str(k*.02):{'pairs':len(v),'median':float(np.median(v)),
            'p90':float(np.quantile(v,.9))} for k,v in asymmetry.items()},
        'scope':'Read-only short-window analysis. Load bouts are not qualified steps: preceding flight and future support may lie outside the window. No learned recovery, action selection or fitted dynamics.'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Transient foot responses</title>'
        '<style>body{font:17px/1.5 system-ui;margin:2rem auto;max-width:1500px;padding:1rem}img{width:100%}</style>'
        '<h1>Foot clearance, placement and loading over time</h1><p>All 12 states and 16 signed corrections are shown. '
        'Black is the matched zero correction. Blue curves are interventions, not learned policies. '
        'The plotted foot has the lower initial load; this does not declare intended swing.</p>'
        f'<p>{len(observed)} pairs have an observed sustained-load onset in both recordings: '
        f'{report["earlier_at_least_one_sample"]} earlier, {report["later_at_least_one_sample"]} later, '
        f'{report["same_sample"]} at the same 20 ms sample. These are not qualified extra steps or recovery.</p>'
        '<p>The threshold is 10% body weight held for at least 80 ms. Already-loaded feet and unobserved later '
        'loadings are censored explicitly. Current kinematics and preceding 2 ms contact loads remain distinct.</p>'
        '<p><a href="report.json">Measurements, censoring and thresholds</a> · <a href="../index.html">Finite response overview</a></p>'
        +''.join(f'<h2>{n[:-4]}</h2><img src="{n}" alt="All correction trajectories for {n[:-4]}">' for n in plot_files)+'</html>')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','measurement_sha256')}),flush=True)


if __name__=='__main__':main()
