"""Saved-trace diagnostics and source-cluster acquisition summaries."""
import json
from pathlib import Path

import numpy as np

from human_fly.evaluation_statistics import survival_curve, wilson
from human_fly.mobility_review_plan import FAMILIES, GATES
from human_fly.mobility_evaluation import completed_mobility_case
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest


def source_estimate(values, sources, *, seed=71107400, resamples=2000):
    values=np.array([np.nan if v is None else v for v in values],dtype=float)
    sources=np.asarray(sources);labels=np.unique(sources)
    def finite_mean(v):
        v=v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan
    means=np.array([finite_mean(values[sources==s]) for s in labels])
    rng=np.random.default_rng(seed)
    sampled=means[rng.integers(len(labels),size=(resamples,len(labels)))]
    counts=np.isfinite(sampled).sum(1)
    boot=np.nansum(sampled,axis=1)[counts>0]/counts[counts>0]
    mean=finite_mean(means)
    return dict(mean=None if not np.isfinite(mean) else mean,
        cluster_percentile_95=np.quantile(boot,[.025,.975]).tolist() if len(boot) else None,
        available_cases=int(np.isfinite(values).sum()),available_source_clusters=int(np.isfinite(means).sum()),
        source_clusters=len(labels),resamples=resamples,defined_bootstrap_samples=len(boot),seed=seed)


def family_summary(rows):
    if not rows or len({r['case']['id'] for r in rows})!=len(rows):raise ValueError('Unique nonempty cases required')
    sources=[r['case']['source_seed'] for r in rows]
    acquisition=[r['mobility_metrics']['acquisition'] for r in rows]
    survivors=sum(a['horizon_survivor'] for a in acquisition)
    successes=sum(a['acquisition_success'] for a in acquisition)
    values=dict(restricted_mean_seconds=[r['outcome']['time'] for r in rows],
        survival_fraction=[a['horizon_survivor'] for a in acquisition],
        acquisition_fraction=[a['acquisition_success'] for a in acquisition],
        velocity_error_m_s=[r['mean_com_velocity_error_m_s'] for r in rows],
        com_displacement_error_m=[r['mobility_metrics']['horizontal_displacement_error_m'] for r in rows])
    return dict(cases=len(rows),source_clusters=len(set(sources)),survivors=survivors,successes=successes,
        invalids=sum(r['invalid'] is not None for r in rows),physical_falls=sum(r['first_failure_time'] is not None for r in rows),
        estimates={key:source_estimate(value,sources) for key,value in values.items()},
        survival=survival_curve([(r['outcome']['time'],r['outcome']['event']) for r in rows],30.),
        descriptive_unclustered_wilson_95=dict(survival=wilson(survivors,len(rows)),acquisition=wilson(successes,len(rows))))


def summarize(rows, cases):
    by_id={r['case']['id']:r for r in rows}
    if len(rows)!=600 or len(by_id)!=600 or len(cases)!=600 or set(by_id)!={c['id'] for c in cases}:
        raise ValueError('Require all600 unique sealed cases')
    if any(by_id[c['id']]['case']!=c for c in cases):raise ValueError('Physical case identity changed')
    families={}
    for family in FAMILIES:
        subset=[r for r in rows if r['case']['mobility_family']==family]
        if len(subset)!=100 or any(sum(r['case']['source_seed']==s for r in subset)!=10 for s in range(40,50)):
            raise ValueError('Require100 paired cases from ten source families')
        summary=family_summary(subset)
        key='transition_pattern' if family=='transitions' else 'requested_speed'
        strata=sorted({str(r['case'][key]) for r in subset})
        summary['subgroups']={label:family_summary([r for r in subset if str(r['case'][key])==label]) for label in strata}
        summary['acquisition_gate_passed']=(summary['survivors']>=GATES['minimum_survivors_per_family'] and
            summary['successes']>=GATES['minimum_successes_per_family'] and summary['invalids']==0)
        families[family]=summary
    return dict(families=families,acquisition_gate_passed=all(x['acquisition_gate_passed'] for x in families.values()),
        interpretation='One training seed; ten source families, paired starts. Pointwise source-cluster intervals. Missing velocity evidence stays missing; invalids remain acquisition failures. Family admission is not every-speed certification or recovery/promotion.')


def mechanics_diagnostics(traces, outcome_time):
    t=np.asarray(traces['time']);keep=t<=outcome_time+1e-8
    names=list(traces['marker_names']);markers=traces['model_markers'][keep]
    hip=markers[:,names.index('femur_l'),:2]-markers[:,names.index('femur_r'),:2]
    usable=np.linalg.norm(hip,axis=1)>1e-6
    heading=np.unwrap(np.arctan2(hip[usable,1],hip[usable,0])-np.pi/2)
    loads=np.asarray(traces['foot_load']).reshape(-1,2)
    load_time=np.asarray(traces['foot_load_time'])
    np.testing.assert_allclose(load_time,t[1:]-.002,rtol=0,atol=1e-8)
    loaded=load_time<=outcome_time+1e-8;loads=loads[loaded];load_time=load_time[loaded]
    contact=loads>1. # Diagnostic threshold, not force supplied to any controller.
    events=[]
    for side in range(2):
        changes=np.flatnonzero(np.diff(contact[:,side].astype(int)))+1
        events.append([dict(time=float(load_time[i]),loaded=bool(contact[i,side])) for i in changes])
    def norms(key):
        v=np.linalg.norm(traces[key][keep],axis=1)
        return dict(mean=float(v.mean()),p90=float(np.quantile(v,.9)),maximum=float(v.max()))
    clearance=np.asarray(traces['toe_heel_clearance'])[keep]
    return dict(through_outcome_time=float(outcome_time),hip_axis_heading_change_rad=float(heading[-1]-heading[0]) if len(heading)>1 else None,
        heading_usable_frames=int(usable.sum()),heading_degenerate_frames=int((~usable).sum()),
        heading_definition='Horizontal left-minus-right femur axis minus pi/2; proxy, not facing-preservation admission.',
        linear_momentum_norm=norms('linear_momentum'),angular_momentum_norm=norms('angular_momentum'),
        toe_heel_clearance_minimum_m=clearance.min(axis=0).tolist(),
        toe_heel_clearance_median_m=np.median(clearance,axis=0).tolist(),
        foot_load_threshold_N=1.,foot_order=['right','left'],solver_load_lag_seconds=.002,
        load_fraction=(contact.mean(axis=0).tolist() if len(contact) else [None,None]),
        foot_load_changes=events,foot_load_samples=len(loads),
        interpretation='Saved mechanics through first adverse outcome only; complete fall traces remain archived.')


def save_case_receipt(folder, row, identity):
    folder=Path(folder)
    with np.load(folder/'traces.npz',allow_pickle=False) as traces:
        diagnostics=mechanics_diagnostics(traces,row['outcome']['time'])
    write_json(folder/'mobility-diagnostics.json',diagnostics)
    write_json(folder/'identity.json',identity)
    write_json(folder/'receipt.json',dict(metrics_sha256=digest(folder/'mobility-metrics.json'),
                                         diagnostics_sha256=digest(folder/'mobility-diagnostics.json')))


def completed_case(folder, case, identity):
    row=completed_mobility_case(folder,case,identity)
    folder=Path(folder);receipt=json.loads((folder/'receipt.json').read_text())
    if digest(folder/'mobility-diagnostics.json')!=receipt['diagnostics_sha256']:
        raise ValueError('Changed saved mechanics diagnostics')
    return row


def prepare_output(root, identity):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'failure.json').exists() or (root/'report.json').exists():raise ValueError('Completed or failed review cannot repeat')
    if (root/'identity.json').exists():
        if json.loads((root/'identity.json').read_text())!=identity:raise ValueError('Review identity changed')
    else:
        if any(p.name!='review.lock' for p in root.iterdir()):raise ValueError('Unidentified output cannot be reused')
        write_json(root/'identity.json',identity)
    (root/'segments').mkdir(exist_ok=True)


def saved_and_remaining(root, cases, identity):
    rows,todo=[],[]
    for case in cases:
        folder=Path(root)/'cases'/case['id']
        if folder.exists():rows.append(completed_case(folder,case,identity))
        else:todo.append(case)
    return rows,todo
