"""Measured momentum and contact timing for two labelled teacher interventions."""
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.plot_impulse_mechanics import load, sha256


def main():
    root=Path('artifacts/biomechanics/correction-mechanics-20261102')
    report=json.loads((root/'report.json').read_text())
    cases=[('right-jab-10Ns',640,'early',1,0),('back-sustained-10Ns',643,'late',0,1)]
    evidence=[];ends=[]
    fig,axes=plt.subplots(6,2,figsize=(14,16),sharex='col',layout='constrained')
    for column,(scenario,seed,branch,linear_axis,angular_axis) in enumerate(cases):
        row=next(r for r in report['cases'] if (r['scenario'],r['seed'],r['branch'])==(scenario,seed,branch))
        baseline_row=next(r for r in report['cases'] if (r['scenario'],r['seed'],r['branch'])==(scenario,seed,'baseline'))
        trial=load(Path(row['pushed']));calm=load(Path(row['calm']));baseline=load(Path(baseline_row['pushed']))
        ends.append(max(x['time'][-1] for x in (trial,calm,baseline)))
        for key in trial['initial']:
            np.testing.assert_array_equal(trial['initial'][key],calm['initial'][key])
            np.testing.assert_array_equal(trial['initial'][key],baseline['initial'][key])
        contact=json.loads(Path(row['contacts_report']).read_text())
        ax=axes[:,column];time=trial['time'];takeover=trial['metrics']['correction']['takeover_time']
        pulse=trial['metrics']['disturbances']['config']['push']
        ax[0].step(time[:-1],trial['force'][:,linear_axis],where='post',color='#b65b21')
        ax[0].set(title=f'{scenario} · seed {seed} · {branch} teacher takeover',ylabel='Applied force (N)')
        for name,item,color,style in [('Pure fly, pushed',baseline,'#b35b59','-'),
                                     ('Same takeover, calm',calm,'#888888','--'),
                                     ('Fly → teacher, pushed',trial,'#147e71','-')]:
            desired=1. if linear_axis==0 else 0.
            mass=item['bodyweight']/9.81
            ax[1].plot(item['time'],mass*(item['velocity'][:,linear_axis]-desired),color=color,ls=style,label=name)
            ax[2].plot(item['time'],item['angular'][:,angular_axis],color=color,ls=style,label=name)
            if item['metrics']['physical_fall']:
                for panel in ax:panel.axvline(item['metrics']['physical_fall']['time'],color=color,ls=':',alpha=.5)
        ax[1].set_ylabel(f'Momentum error {"XY"[linear_axis]} (kg m/s)');ax[1].legend(fontsize=8)
        ax[2].set_ylabel(f'Net L{"XYZ"[angular_axis]} (kg m²/s)')
        regions=trial['regions'];np.testing.assert_allclose(sum(regions.values()),trial['angular'],atol=1e-10)
        for name,values,color in [('Arms',regions['right-arm']+regions['left-arm'],'#b78021'),
                                 ('Trunk/head/pelvis',regions['trunk-head-pelvis'],'#bf5d83'),
                                 ('Legs',regions['right-leg']+regions['left-leg'],'#3475b5')]:
            ax[3].plot(time,values[:,angular_axis],label=name,color=color)
        ax[3].plot(time,trial['angular'][:,angular_axis],color='#147e71',label='Whole body',lw=2)
        ax[3].set_ylabel('Regional L, same axis');ax[3].legend(fontsize=8)
        for side,label,style in ((0,'Right foot','-'),(1,'Left foot','--')):
            ax[4].plot(trial['contact_time'],trial['loads'][:,side]/trial['bodyweight'],style,color='#147e71',label=label)
        ax[4].set_ylabel('Foot load / body weight');ax[4].legend(fontsize=8)
        events=[]
        for condition,detail,color,marker in [('calm',contact['calm'],'#888888','o'),('pushed',contact['pushed'],'#147e71','s')]:
            for side,filled in [('r',True),('l',False)]:
                selected=[e for e in detail['events'] if e['qualified_load_bearing_touchdown'] and e['side']==side]
                ax[5].scatter([e['time'] for e in selected],[e['foot_origin_relative_com_world'][linear_axis] for e in selected],
                    label=f'{condition}, {side}',marker=marker,edgecolor=color,facecolor=color if filled else 'none',s=35)
                events.extend({'condition':condition,**e} for e in selected)
        ax[5].set(ylabel=f'Loaded foot minus COM {"XY"[linear_axis]} (m)',xlabel='Simulation time (s)')
        ax[5].legend(fontsize=8,ncol=2)
        for panel in ax:
            panel.axvspan(pulse['start_seconds'],pulse['start_seconds']+pulse['duration_seconds'],color='#dfaa6a',alpha=.17)
            panel.axvline(takeover,color='#8e5daa',ls='--',lw=1)
            panel.grid(alpha=.2)
        evidence.append({'scenario':scenario,'seed':seed,'branch':branch,'teacher_takeover_time':takeover,
            'qualified_events':events,'alignment':row['qualified_post_push_alignment'],
            'pushed':row['pushed'],'calm':row['calm'],'contacts_report':row['contacts_report'],
            'pushed_telemetry_sha256':sha256(Path(row['pushed'])/'telemetry.json'),
            'calm_telemetry_sha256':sha256(Path(row['calm'])/'telemetry.json')})
    fig.suptitle('Teacher corrections from fly-reached states — not newly learned fly recoveries\n'
        'Purple: teacher takeover. Dotted vertical lines: falls. Contact loads are sampled 2 ms before the aligned body state.\n'
        'Foot markers require clearance and sustained load; momentum decomposition does not establish muscle-level causality.',fontsize=12)
    for suffix,limits in [('',None),('-push-zoom',(1.1,4.))]:
        for column in range(2):
            for ax in axes[:,column]:ax.set_xlim(*(limits or (0.,ends[column])))
        for extension in ('png','svg'):fig.savefig(root/f'mechanics{suffix}.{extension}',dpi=140)
    plt.close(fig)
    shutil.copy2(__file__,root/Path(__file__).name)
    (root/'plot-evidence.json').write_text(json.dumps({'cases':evidence,
        'scope':'Selected teacher-intervention measurements and same-schedule calm controls; no learned-fly or extra-step claim.'},indent=2)+'\n')
    print(root/'mechanics-push-zoom.png',flush=True)


if __name__=='__main__':main()
