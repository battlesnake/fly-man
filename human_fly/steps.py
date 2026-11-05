"""Conservative offline qualifiers for measured foot contacts, not step intent."""
import numpy as np
from human_fly.balance import footfall_events


def capsule_floor_clearance(position, rotation, radius, half_length, floor_z=0.):
    """Minimum signed height of a capsule above a horizontal plane."""
    return float(position[2]-abs(np.asarray(rotation).reshape(3,3)[2,2])*half_length-radius-floor_z)


def qualify_touchdowns(telemetry, clearance, mass_kg, gravity=9.81,
                      minimum_clearance=.015, load_fraction=.1, load_dwell=.08):
    """Add flight clearance and sustained load evidence to the existing contacts.

    Loads are the recorded solver forces, not forces recomputed during replay.
    Clearance is the lowest enabled foot collision geometry, not the ankle origin.
    Samples are conservative: dwell spans sample timestamps, not sample count*dt.
    """
    if len(telemetry)!=len(clearance) or mass_kg<=0:
        raise ValueError('Matched frames and positive body mass required')
    threshold=mass_kg*gravity*load_fraction
    result=[]
    for event in footfall_events(telemetry):
        side=event['side']; t=event['time']
        flight_start=t-event['preceding_air_seconds']
        air=[clearance[i][side] for i,r in enumerate(telemetry)
             if flight_start-1e-9<=r['time']<t-1e-9]
        bout=[]
        for r in telemetry:
            if r['time']<t-1e-9: continue
            foot=r['balance']['feet'][side]
            if not foot['contact']: break
            bout.append(r)
        longest=0.; start=None; supported=None; peak=0.
        for r in bout:
            force=r['balance']['feet'][side]['normal_force_newtons']
            peak=max(peak,force)
            if force>=threshold:
                if start is None: start=r['time']
                longest=max(longest,r['time']-start)
                if supported is None and r['time']-start>=load_dwell-1e-9:
                    supported=start
            else: start=None
        max_clearance=float(max(air)) if air else 0.
        enough_clearance=max_clearance>=minimum_clearance
        enough_load=supported is not None
        row=bout[0]
        relative=(np.asarray(event['position_world'])-row['balance']['com_world']).tolist()
        result.append({**event,'peak_preceding_foot_clearance_m':max_clearance,
            'longest_continuous_load_seconds':longest,
            'first_sustained_load_time':supported,'peak_normal_force_newtons':peak,
            'foot_origin_relative_com_world':relative,
            'qualified_load_bearing_touchdown':enough_clearance and enough_load,
            'clearance_pass':enough_clearance,'load_pass':enough_load})
    return {'criteria':{'minimum_air_seconds':.06,'minimum_contact_seconds':.04,
            'minimum_peak_flight_clearance_m':minimum_clearance,
            'normal_force_threshold_newtons':threshold,'load_fraction_body_weight':load_fraction,
            'minimum_continuous_load_seconds':load_dwell},'events':result,
        'scope':'Offline, explicit stricter subset of physical contacts. Does not establish an extra step, adaptive intent, or recovery causality.'}
