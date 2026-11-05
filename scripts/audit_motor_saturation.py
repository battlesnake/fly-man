"""Read-only local actuator derivatives on recorded training-pool states."""
import json
from pathlib import Path
import numpy as np


def main():
    root=Path('artifacts/verification/motor-saturation-20261103');root.mkdir(parents=True,exist_ok=False)
    source=Path('artifacts/verification/temporal-exploration-clipped-20261103')
    assert json.loads((source/'review-complete.json').read_text())['completed']
    groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    anatomy=json.loads(Path('configs/fullbody-actuator-groups.json').read_text())
    mapping=np.full(700,-1,dtype=int)
    for index,group in enumerate(groups):
        assert np.all(mapping[group]==-1);mapping[group]=index
    assert len(groups)==138 and np.all(mapping>=0)
    regions={'commands':np.arange(138),'arm_muscles':np.asarray(anatomy['arm_indices']),
        'leg_muscles':np.asarray(anatomy['leg_indices']),
        'remaining_upper_muscles':np.asarray(sorted(set(range(700))-set(anatomy['arm_indices'])-set(anatomy['leg_indices'])))}
    values={name:[] for name in regions};episodes=[]
    for path in sorted(source.glob('*/*/seed-*/metrics.json')):
        metrics=json.loads(path.read_text());end=metrics['physical_fall']['time'] if metrics['physical_fall'] else metrics['simulation_seconds']
        with np.load(path.parent/'traces.npz') as trace,np.load(path.parent/'exploration.npz') as commands:
            mean=commands['mean'][trace['observation_time']<end-1e-9].astype(float)
        assert mean.shape[1]==138 and np.max(np.abs(mean))<=1.
        for name,indices in regions.items():values[name].append(mean[:,indices if name=='commands' else mapping[indices]].ravel())
        episodes.append({'path':str(path.parent),'rows':len(mean)})
    assert len(episodes)==24
    summaries={}
    for name,parts in values.items():
        mean=np.concatenate(parts);tanh_slope=1.-mean**2
        excitation=1./(1.+np.exp(-5.*(mean-.5)));sigmoid_slope=5.*excitation*(1.-excitation)
        combined=tanh_slope*sigmoid_slope
        summaries[name]={'scalar_count':len(mean),'fraction_abs_mean_above_0_98':float(np.mean(np.abs(mean)>.98)),
            'fraction_tanh_slope_below_1e_4':float(np.mean(tanh_slope<1e-4)),
            'fraction_combined_slope_below_1e_4':float(np.mean(combined<1e-4)),
            'mean_tanh_slope':float(tanh_slope.mean()),
            'tanh_slope_quantiles':np.quantile(tanh_slope,[0.,.1,.5,.9,1.]).tolist(),
            'sigmoid_slope_quantiles':np.quantile(sigmoid_slope,[0.,.1,.5,.9,1.]).tolist(),
            'combined_slope_quantiles':np.quantile(combined,[0.,.1,.5,.9,1.]).tolist()}
    report={'completed':True,'episodes':episodes,'summary':summaries,
        'scope':'Analytical local derivatives on pre-fall training-pool recordings. No fitting, simulation or control change. Small channel derivatives do not prove that all policy gradients vanish or identify the cause of failed learning.',
        'interpretation':'The current learned readout acts before tanh; the offline teaching plan adds a bounded correction after tanh. Both still pass through the muscle sigmoid. A different graph-derived motor interface would need separate parity, learning and physical qualification.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'}),flush=True)


if __name__=='__main__':main()
