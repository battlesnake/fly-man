"""Physical balance measurements and explicitly defined recovery diagnostics."""
import mujoco
import numpy as np
from human_fly.disturbances import pulse_schedule


def sample_balance(base):
    m, d = base.model, base.data
    mujoco.mj_subtreeVel(m, d)
    pelvis = base.pelvis_id
    upper = m.body('thoracic1').id
    axis = d.xpos[upper] - d.xpos[pelvis]
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, pelvis, velocity, 0)
    forward = d.xmat[pelvis].reshape(3,3)[:,0]
    if not hasattr(base,'_balance_foot_bodies'):
        base._balance_foot_bodies={side:{m.body(f'{name}_{side}').id for name in ('talus','calcn','toes')} for side in ('r','l')}
    foot_forces={'r':0.,'l':0.}; floor=m.geom('floor').id
    contact_force=np.zeros(6)
    for index,contact in enumerate(d.contact[:d.ncon]):
        if floor not in (contact.geom1,contact.geom2): continue
        geom=contact.geom2 if contact.geom1==floor else contact.geom1
        for side,bids in base._balance_foot_bodies.items():
            if int(m.geom_bodyid[geom]) in bids:
                mujoco.mj_contactForce(m,d,index,contact_force)
                foot_forces[side]+=max(0.,float(contact_force[0]))
    return {'com_world':d.subtree_com[pelvis].copy().tolist(),
            'com_velocity_world':d.subtree_linvel[pelvis].copy().tolist(),
            'whole_body_angular_momentum':d.subtree_angmom[pelvis].copy().tolist(),
            'pelvis_angular_velocity_world':velocity[:3].tolist(),
            'pelvis_height':float(d.xpos[pelvis,2]),
            'upright_cosine':float(axis[2]/max(np.linalg.norm(axis),1e-12)),
            'heading_radians':float(np.arctan2(forward[1],forward[0])),
            'arm_angular_momentum':{side:d.subtree_angmom[m.body(f'humerus_{side}').id].copy().tolist() for side in ('r','l')},
            'feet':{side:{'normal_force_newtons':foot_forces[side],'contact':foot_forces[side]>2.,
                          'position_world':d.xpos[m.body(f'calcn_{side}').id].copy().tolist()} for side in ('r','l')}}


def footfall_events(telemetry, minimum_air=.06, minimum_contact=.04):
    """Debounced physical touchdowns at control-step resolution, not intent labels."""
    events=[]
    for side in ('r','l'):
        air=None; pending=None
        for row in telemetry:
            foot=row.get('balance',{}).get('feet',{}).get(side)
            if foot is None: continue
            t=row['time']
            if not foot['contact']:
                air=t if air is None or pending is not None else air; pending=None
            elif pending is not None:
                if t-pending['time']>=minimum_contact-1e-9:
                    events.append(pending); air=None; pending=None
            elif air is not None and t-air>=minimum_air-1e-9:
                pending={'side':side,'time':t,'preceding_air_seconds':t-air,
                         'position_world':foot['position_world']}
            else:
                air=None
    return sorted(events,key=lambda event:(event['time'],event['side']))


def stable(state, speed=1., tolerance=.35, upright=.85, height=.75):
    return bool(np.linalg.norm(np.asarray(state['com_velocity_world'])[:2]-[speed,0]) <= tolerance
            and state['upright_cosine'] >= upright and state['pelvis_height'] >= height
            and np.linalg.norm(np.asarray(state['pelvis_angular_velocity_world'])[:2]) <= 2.5)


def align_footfalls(actual, reference, reference_end, maximum_shift=.2):
    """Monotone same-foot time matching; unmatched contacts are inspection candidates."""
    if maximum_shift<=0: raise ValueError('A positive matching window is required')
    result=[]
    for side in ('r','l'):
        a=[e for e in actual if e['side']==side and e['time']<reference_end]
        b=[e for e in reference if e['side']==side and e['time']<reference_end]
        cost=np.full((len(a)+1,len(b)+1),np.inf);cost[:,0]=np.arange(len(a)+1);cost[0,:]=np.arange(len(b)+1)
        route={}
        for i in range(1,len(a)+1):
            for j in range(1,len(b)+1):
                difference=abs(a[i-1]['time']-b[j-1]['time'])
                options=[(cost[i-1,j]+1,'actual'),(cost[i,j-1]+1,'reference')]
                if difference<=maximum_shift: options.insert(0,(cost[i-1,j-1]+difference/maximum_shift,'match'))
                cost[i,j],route[i,j]=min(options,key=lambda item:item[0])
        matches={};i,j=len(a),len(b)
        while i and j:
            step=route[i,j]
            if step=='match': matches[i-1]=j-1;i-=1;j-=1
            elif step=='actual': i-=1
            else: j-=1
        for i,event in enumerate(a):
            ref=b[matches[i]] if i in matches else None
            result.append({'actual':event,'matched_calm':ref,
                'seconds_earlier_than_matched_calm':ref['time']-event['time'] if ref else None,
                'status':'matched' if ref else 'unmatched_within_time_window'})
    result.extend({'actual':event,'matched_calm':None,'seconds_earlier_than_matched_calm':None,
                   'status':'calm_observation_ended'} for event in actual if event['time']>=reference_end)
    return sorted(result,key=lambda row:(row['actual']['time'],row['actual']['side']))


def recovery_summary(telemetry, metrics, dwell=1.):
    config=metrics.get('disturbances',{}).get('config',{})
    if 'pushes' in config:
        pulses=pulse_schedule(config); outcomes=[]
        observed_end=telemetry[-1]['time']
        cancelled=metrics.get('disturbances',{}).get('pushes_cancelled_at_seconds')
        for index,pulse in enumerate(pulses):
            start=pulse['start_seconds']; end=start+pulse['duration_seconds']
            next_start=pulses[index+1]['start_seconds'] if index+1<len(pulses) else float('inf')
            until=min(observed_end,next_start)
            if cancelled is not None and start>=cancelled-1e-9:
                result={'classification':'not_applied_after_fall'}
            elif start>=observed_end-1e-9:
                result={'classification':'not_reached'}
            elif end>until+1e-9:
                result={'classification':'incomplete_pulse'}
            else:
                window=[r for r in telemetry if start-1e-9<=r['time']<=until+1e-9]
                clipped={'disturbances':{'config':{'push':pulse}}}
                for key in ('physical_fall','invalid_transition'):
                    if metrics.get(key) and metrics[key]['time']<=until+1e-9:
                        clipped[key]=metrics[key]
                result=recovery_summary(window,clipped,dwell)
                if next_start<=observed_end+1e-9:
                    if result['classification']=='recovered_through_observation_horizon':
                        result['classification']='recovered_before_next_push'
                    elif result['classification']=='recovery_not_established':
                        result['classification']='censored_by_next_push'
            outcomes.append({'index':index,'pulse':pulse,'observed_until_seconds':until,
                             'observation_end_reason':'next_push' if next_start<=observed_end else 'recording_end',**result})
        failed=metrics.get('physical_fall') is not None or metrics.get('invalid_transition') is not None
        good={'maintained_stability','recovered_before_next_push','recovered_through_observation_horizon'}
        classification='sequence_fell_or_invalid' if failed else 'sequence_stable_through_observation_horizon' if outcomes and all(r['classification'] in good for r in outcomes) else 'sequence_recovery_not_established'
        return {'classification':classification,'recovery_seconds':None,'per_push':outcomes,
                'scope':'Per-push windows end at the next push or recording end; later falls still fail the complete sequence. No extra-step claim is inferred from stability alone.'}
    pulse = config.get('push')
    if not pulse:
        return {'classification':'no_push','recovery_seconds':None}
    end = pulse['start_seconds'] + pulse['duration_seconds']
    start_good = None
    first_recovery = None
    departed = False
    tail = []
    for row in telemetry:
        if row['time'] < pulse['start_seconds']-1e-8:
            continue
        good = stable(row['balance'])
        departed |= not good
        if row['time'] < end-1e-8:
            continue
        tail.append(row)
        start_good = row['time'] if good and start_good is None else start_good if good else None
        if first_recovery is None and departed and start_good is not None and row['time']-start_good >= dwell-1e-8:
            first_recovery = start_good
    final_dwell = bool(tail and start_good is not None and tail[-1]['time']-start_good >= dwell-1e-8)
    failed = metrics.get('physical_fall') is not None or metrics.get('invalid_transition') is not None
    if not tail:
        classification = 'no_post_push_observation'
    elif failed:
        classification = 'fell_or_invalid'
    elif not departed and final_dwell:
        classification = 'maintained_stability'
    elif first_recovery is not None and final_dwell:
        classification = 'recovered_through_observation_horizon'
    else:
        classification = 'recovery_not_established'
    return {'classification':classification,
            'recovery_seconds':max(0.,start_good-end) if classification=='recovered_through_observation_horizon' else None,
            'first_sustained_band_entry_seconds':None if first_recovery is None else max(0.,first_recovery-end),
            'departed_stability_band':departed, 'final_stable_dwell':final_dwell,
            'criteria':{'command_world_xy_mps':[1.,0.], 'velocity_error_mps':.35,
                        'minimum_upright_cosine':.85,'minimum_pelvis_height_m':.75,
                        'max_roll_pitch_angular_speed_rad_s':2.5,'dwell_seconds':dwell},
            'scope':'Finite-horizon diagnostic; does not prove general robustness or causal arm benefit'}
