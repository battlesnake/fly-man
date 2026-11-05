"""Offline collision clearance and load-bearing contact review of matched runs."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from human_fly.balance import align_footfalls
from human_fly.stage0 import load_components,sha256
from human_fly.steps import capsule_floor_clearance,qualify_touchdowns


def inspect(base,path):
    metrics=json.loads((path/'metrics.json').read_text())
    rows=json.loads((path/'telemetry.json').read_text())
    m,d=base.model,base.data;floor=m.geom('floor').id
    # These pinned rigs have no explicit contact-pair overrides. Fail if changed.
    assert m.npair==0
    assert int(m.geom_type[floor])==int(mujoco.mjtGeom.mjGEOM_PLANE)
    geoms={}
    for side in ('r','l'):
        bodies={m.body(f'{name}_{side}').id for name in ('talus','calcn','toes')}
        geoms[side]=[i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in bodies and
            ((m.geom_contype[i]&m.geom_conaffinity[floor]) or (m.geom_contype[floor]&m.geom_conaffinity[i]))]
        assert len(geoms[side])==5
        assert all(int(m.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_CAPSULE) for i in geoms[side])
    clearance=[]
    with np.load(path/'traces.npz') as data:
        states=data['integration_state']
        np.testing.assert_allclose(data['state_time'],[r['time'] for r in rows],atol=1e-12)
        for state in states:
            mujoco.mj_setState(m,d,state,metrics['state_spec'])
            mujoco.mj_kinematics(m,d)
            np.testing.assert_allclose(d.geom_xmat[floor].reshape(3,3)[:,2],[0,0,1],atol=1e-12)
            clearance.append({side:min(capsule_floor_clearance(d.geom_xpos[i],d.geom_xmat[i],
                m.geom_size[i,0],m.geom_size[i,1],d.geom_xpos[floor,2]) for i in ids)
                for side,ids in geoms.items()})
    end=metrics['physical_fall']['time'] if metrics['physical_fall'] else rows[-1]['time']
    valid=[r for r in rows if r['time']<=end+1e-9]
    result=qualify_touchdowns(valid,clearance[:len(valid)],float(m.body_mass.sum()),abs(m.opt.gravity[2]))
    result.update(path=str(path),trace_sha256=sha256(path/'traces.npz'),observation_end=end,
        foot_collision_geometries={side:[m.geom(i).name for i in ids] for side,ids in geoms.items()},
        frames=[{'time':r['time'],'clearance_m':c} for r,c in zip(rows,clearance)])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calm',type=Path,required=True);p.add_argument('--pushed',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--zoom',type=float,nargs=2,default=(4.3,5.5),metavar=('START','END'),
        help='Time interval for the additional close contact plot')
    args=p.parse_args()
    if not 0<=args.zoom[0]<args.zoom[1]:p.error('Zoom requires 0 <= start < end')
    env,norm,_,_=load_components('zero',False,30,'full')
    try: calm=inspect(env.unwrapped,args.calm);pushed=inspect(env.unwrapped,args.pushed)
    finally:norm.close()
    a=[e for e in pushed['events'] if e['qualified_load_bearing_touchdown']]
    b=[e for e in calm['events'] if e['qualified_load_bearing_touchdown']]
    report={'calm':calm,'pushed':pushed,
        'qualified_alignment':align_footfalls(a,b,calm['observation_end']),
        'plot_zoom_seconds':list(args.zoom),
        'scope':'Stricter contact evidence at 20 ms sampling. No force or dynamics rerun and no policy inference; original solver loads plus collision-geometry kinematics.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex='col')
    for label,source,path in [('calm',calm,args.calm),('pushed',pushed,args.pushed)]:
        rows=json.loads((path/'telemetry.json').read_text())
        times=np.asarray([r['time'] for r in rows])
        for column,side in enumerate(('r','l')):
            axes[0,column].plot(times,[r['clearance_m'][side]*100 for r in source['frames']],label=label)
            axes[1,column].plot(times,[r['balance']['feet'][side]['normal_force_newtons'] for r in rows],label=label)
            axes[0,column].set_title(f'{side.upper()} foot collision clearance and load')
            for event in source['events']:
                if event['side']==side and event['qualified_load_bearing_touchdown']:
                    axes[1,column].axvline(event['time'],alpha=.2,color='C0' if label=='calm' else 'C1')
    for ax in axes[0]:
        ax.axhline(calm['criteria']['minimum_peak_flight_clearance_m']*100,color='black',ls='--',alpha=.4)
        ax.set_ylabel('lowest foot geometry (cm)');ax.legend()
    for ax in axes[1]:
        ax.axhline(calm['criteria']['normal_force_threshold_newtons'],color='black',ls='--',alpha=.4)
        ax.set_ylabel('normal force (N)');ax.set_xlabel('simulation seconds');ax.legend()
    fig.suptitle('Recorded contacts with a conservative load-bearing qualifier; no extra-step claim')
    fig.tight_layout();fig.savefig(args.output.with_suffix('.png'),dpi=150)
    for ax in axes.flat:ax.set_xlim(*args.zoom)
    fig.savefig(args.output.with_name(args.output.stem+'-contact-zoom.png'),dpi=150)
    plt.close(fig)
    print(json.dumps({'output':str(args.output),'calm_contacts':len(calm['events']),
        'pushed_contacts':len(pushed['events']),'calm_qualified':len(b),'pushed_qualified':len(a),
        'advanced':[(r['actual']['time'],r['seconds_earlier_than_matched_calm'])
            for r in report['qualified_alignment'] if (r['seconds_earlier_than_matched_calm'] or 0)>.04]}),flush=True)


if __name__=='__main__':main()
