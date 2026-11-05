"""Load-bearing state/onset metrics at actual solver timestamps, not touchdown."""
import json
from pathlib import Path
import numpy as np
from human_fly.short_predictor import digest


def native_load_targets(cases,threshold):
    result=[]
    for case in cases:
        branches=[]
        for branch in case['branches']:
            p=Path(branch['path'])/'measurements.json';assert digest(p)==branch['measurements_sha256']
            frames=json.loads(p.read_text());assert len(frames)==10
            times=np.array([f['time'] for f in frames])
            load_times=np.array([[f['feet'][s]['normal_force_time'] for s in ('r','l')] for f in frames])
            np.testing.assert_allclose(times[:,None]-load_times,.002,rtol=0,atol=1e-9)
            np.testing.assert_allclose(np.diff(times),.02,rtol=0,atol=1e-9)
            np.testing.assert_allclose(.1*frames[0]['targets']['mass_kg']*9.81,threshold,rtol=0,atol=1e-8)
            load=np.array([[f['feet'][s]['normal_force_newtons'] for s in ('r','l')] for f in frames]);assert np.isfinite(load).all()
            branches.append(load>=threshold)
        result.append(branches)
    return np.asarray(result,dtype=bool)


def binary_stats(predicted,actual):
    result={}
    for name,value in (('unloaded',False),('loaded',True)):
        p=predicted==value;t=actual==value;tp=int(np.sum(p&t));fp=int(np.sum(p&~t));fn=int(np.sum(~p&t))
        result[name]=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
    recalls=[result[k]['recall'] for k in ('unloaded','loaded')]
    result['balanced_accuracy']=float(np.mean(recalls)) if all(r is not None for r in recalls) else None
    result['passed']=all(result[k]['f1'] is not None and result[k]['f1']>=.9 for k in ('unloaded','loaded'))
    return result


def match_onsets(predicted,actual):
    """Greedy chronological maximum-cardinality matches within two20ms samples."""
    p=np.flatnonzero(np.diff(np.asarray(predicted,dtype=int))==1)+1
    a=np.flatnonzero(np.diff(np.asarray(actual,dtype=int))==1)+1
    i=j=0;errors=[]
    while i<len(p) and j<len(a):
        if p[i]<a[j]-2:i+=1
        elif a[j]<p[i]-2:j+=1
        else:errors.append(float((p[i]-a[j])*.02));i+=1;j+=1
    return dict(predicted=len(p),observed=len(a),matched=len(errors),signed_error_seconds=errors,
        missing=len(a)-len(errors),spurious=len(p)-len(errors),
        observed_left_censored=bool(actual[0]),predicted_left_censored=bool(predicted[0]),
        observed_right_loaded=bool(actual[-1]),predicted_right_loaded=bool(predicted[-1]))


def load_metrics(probabilities,actual,strata):
    probabilities=np.asarray(probabilities);actual=np.asarray(actual,dtype=bool);strata=np.asarray(strata)
    assert probabilities.shape==actual.shape and probabilities.ndim==4 and probabilities.shape[2:]==(10,2)
    assert np.isfinite(probabilities).all() and ((probabilities>=0)&(probabilities<=1)).all()
    predicted=probabilities>=.5
    state={str(s):binary_stats(predicted[strata==s],actual[strata==s]) for s in sorted(set(strata))}
    events=[]
    for i in range(len(actual)):
        for j in range(actual.shape[1]):
            for side in range(2):events.append(dict(case_index=i,variant=j,side=('r','l')[side],stratum=str(strata[i]),**match_onsets(predicted[i,j,:,side],actual[i,j,:,side])))
    def aggregate(rows):
        counts={key:sum(r[key] for r in rows) for key in ('predicted','observed','matched','missing','spurious','observed_left_censored','predicted_left_censored','observed_right_loaded','predicted_right_loaded')}
        err=[e for r in rows for e in r['signed_error_seconds']];den=counts['predicted']+counts['observed']
        return {**counts,'f1':2*counts['matched']/den if den else None,'signed_error_seconds':err,
            'median_absolute_error_seconds':float(np.median(np.abs(err))) if err else None,'maximum_absolute_error_seconds':float(np.max(np.abs(err))) if err else None}
    onsets=aggregate(events);event_pass=onsets['observed']>=10 and onsets['f1'] is not None and onsets['f1']>=.9
    return dict(passed=bool(all(v['passed'] for v in state.values()) and event_pass),state=state,onsets=onsets,
        onset_strata={str(s):aggregate([r for r in events if r['stratum']==s]) for s in sorted(set(strata))},event_rows=events,
        threshold_probability=.5,matching_tolerance_seconds=.04,load_timestamp_lag_seconds=.002,
        scope='Load-bearing threshold states/onsets in20ms samples,not first geometric touchdown; window censoring retained.')
