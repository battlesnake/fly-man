"""Seeded physical forces, applied as world-space wrenches at anatomical points.

Each force is held for one control interval. Anatomical points follow the body;
force directions are world-fixed. This is a disturbance model, not aerodynamics.
"""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np


# Approximate surface locations in the pinned rigid upper body's local frames.
POINTS = {
    "right_shoulder": ("thoracic1", [-.02, 0., .18]),
    "left_shoulder": ("thoracic1", [-.02, 0., -.18]),
    "upper_back": ("thoracic5", [-.06, 0., 0.]),
    "chest": ("thoracic5", [.12, 0., 0.]),
    # Full-body shoulder-region probes: proximal humerus, 4 cm below its origin.
    # Keep the legacy rigid-torso shoulder locations unchanged for comparisons.
    "right_upper_arm": ("humerus_r", [0., -.04, 0.]),
    "left_upper_arm": ("humerus_l", [0., -.04, 0.]),
}


def load_config(path):
    return json.loads(Path(path).read_text()) if path else None


def point_wrench(force, point, centre):
    """MuJoCo xfrc_applied uses force then torque about the body's inertial COM."""
    return np.r_[force, np.cross(point - centre, force)]


def pulse_schedule(config):
    """Resolved pulses; old single-push recordings retain their original format."""
    return config.get('pushes', [config['push']] if config.get('push') else [])


def generate_sequence(spec, seed, dt):
    """Sample a complete open-loop schedule, independently of wind/body feedback."""
    rng = np.random.default_rng(int(seed)+184711)
    count=spec.get('count',6)
    if not isinstance(count,int) or not 1 <= count <= 64:
        raise ValueError('Sequence count must be an integer from 1 to 64')
    def interval(value, minimum):
        pair=np.asarray(value,dtype=float)
        if pair.shape!=(2,) or not np.isfinite(pair).all() or pair[0]<minimum or pair[1]<pair[0]:
            raise ValueError('Invalid sequence interval')
        lo,hi=int(np.ceil(pair[0]/dt-1e-9)),int(np.floor(pair[1]/dt+1e-9))
        if lo>hi: raise ValueError('Sequence interval contains no control-grid sample')
        return float(rng.integers(lo,hi+1)*dt)
    locations=spec.get('locations',['right_upper_arm','left_upper_arm','upper_back','chest'])
    if not locations or any(p not in POINTS and p!='pelvis' for p in locations):
        raise ValueError('Unknown sequence force location')
    profiles=spec['profiles']
    weights=np.asarray([p.get('weight',1.) for p in profiles],dtype=float)
    if not len(profiles) or not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError('Sequence profiles require positive finite weights')
    start=interval(spec.get('first_start_seconds',[.8,1.6]),0.)
    pulses=[]
    for index in range(count):
        profile=profiles[int(rng.choice(len(profiles),p=weights/weights.sum()))]
        force_range=np.asarray(profile['force_newtons'],dtype=float)
        if force_range.shape!=(2,) or not np.isfinite(force_range).all() or force_range[0]<=0 or force_range[1]<force_range[0]:
            raise ValueError('Invalid positive force magnitude range')
        duration=interval(profile['duration_seconds'],dt)
        magnitude=float(rng.uniform(*force_range)); angle=float(rng.uniform(-np.pi,np.pi))
        pulses.append({'id':index,'profile':profile['name'],'location':str(rng.choice(locations)),
                       'start_seconds':start,'duration_seconds':duration,
                       'force_world_newtons':[magnitude*float(np.cos(angle)),magnitude*float(np.sin(angle)),0.]})
        start=round((start+duration+interval(spec.get('gap_seconds',[1.,3.]),dt))/dt)*dt
    return pulses


class Disturbances:
    def __init__(self, base, config, seed):
        self.base, self.config = base, deepcopy(config or {})
        modes=[key for key in ('push','pushes','push_choices','push_sequence') if key in self.config]
        if len(modes)>1: raise ValueError('Choose a single push configuration mode')
        choices = self.config.pop("push_choices", None)
        if choices:
            choice = choices[int(np.random.default_rng(int(seed) + 39171).integers(len(choices)))]
            if choice is not None:
                self.config["push"] = choice
        self.seed = int(seed) + 73471
        self.rng = np.random.default_rng(self.seed)
        self.wind = np.zeros(3)
        self.dt = float(base.dt)
        self.sequence_seed = int(seed)+184711
        self.sequence_spec=self.config.pop('push_sequence',None)
        if self.sequence_spec is not None:
            self.config['pushes']=generate_sequence(self.sequence_spec,seed,self.dt)
        self.pulses=pulse_schedule(self.config)
        self.multiple='pushes' in self.config
        self.cancelled_at=None
        self.active_index=None
        self.resolved=[]
        for index,pulse in enumerate(self.pulses):
            force=np.asarray(pulse.get('force_world_newtons',[0.,0.,0.]),dtype=float)
            start=float(pulse.get('start_seconds',1.)); duration=float(pulse.get('duration_seconds',.1))
            if force.shape!=(3,) or not np.isfinite(force).all(): raise ValueError('Invalid pulse force')
            for value in (start,duration):
                if not np.isfinite(value) or abs(value/self.dt-round(value/self.dt))>1e-7:
                    raise ValueError('Push times must be finite control-grid multiples')
            if start<0 or duration<=0: raise ValueError('Invalid pulse interval')
            if index and start < self.resolved[-1]['end']+self.dt-1e-9:
                raise ValueError('Pushes must be chronological with at least one control interval between them')
            location=pulse.get('location','pelvis'); body=base.pelvis_id; local=None
            if location!='pelvis':
                name,local=POINTS[location]; body=base.model.body(name).id
            self.resolved.append({'force':force,'start':start,'end':start+duration,'body':body,'local':local})
        self.pulse = self.config.get("push", {})
        self.wind_config = self.config.get("wind", {})
        self.wind_cap = float(self.wind_config.get("max_newtons", 0.))
        self.tau = float(self.wind_config.get("correlation_seconds", .6))
        if not np.isfinite([self.wind_cap, self.tau]).all() or self.wind_cap < 0 or self.tau <= 0:
            raise ValueError("Wind needs finite nonnegative magnitude and positive correlation time")
        self.wind_body = base.model.body("thoracic7").id
        self.push_body = base.pelvis_id
        self.local = None
        self.force = np.asarray(self.pulse.get("force_world_newtons", [0., 0., 0.]), dtype=float)
        if self.force.shape != (3,) or not np.isfinite(self.force).all():
            raise ValueError("Push requires a finite world XYZ force vector")
        self.start = float(self.pulse.get("start_seconds", 1.))
        self.duration = float(self.pulse.get("duration_seconds", .1))
        for value in (self.start, self.duration):
            if not np.isfinite(value) or abs(value / self.dt - round(value / self.dt)) > 1e-7:
                raise ValueError("Push start/duration must be finite multiples of the control interval")
        if self.start < 0 or self.duration <= 0:
            raise ValueError("Invalid push interval")
        location = self.pulse.get("location", "pelvis")
        if location != "pelvis":
            name, self.local = POINTS[location]
            self.push_body = base.model.body(name).id
        self.body_ids = [self.wind_body, self.push_body]

    def apply(self):
        base = self.base
        d = base.data
        t = float(d.time)
        if self.multiple:
            self.active_index=next((i for i,p in enumerate(self.resolved) if p['start']<=t+1e-9<p['end']),None)
            if self.cancelled_at is not None and t>=self.cancelled_at-1e-9:
                self.active_index=None
            if self.active_index is not None:
                pulse=self.resolved[self.active_index]
                self.push_body,self.local=pulse['body'],pulse['local']
            self.body_ids=[self.wind_body,self.push_body]
        points = np.array([d.xipos[self.wind_body], d.xipos[self.push_body]])
        if self.local is not None:
            points[1] = d.xpos[self.push_body] + d.xmat[self.push_body].reshape(3, 3) @ self.local
        forces = np.zeros((2, 3))
        if self.wind_cap:
            decay = np.exp(-self.dt / self.tau)
            self.wind[:2] = decay * self.wind[:2] + np.sqrt(1 - decay**2) * self.rng.normal(0, self.wind_cap / 3, 2)
            self.wind *= min(1., self.wind_cap / max(np.linalg.norm(self.wind), 1e-12))
            forces[0] = self.wind * min(1., t / .5)
        if self.multiple and self.active_index is not None:
            forces[1]=self.resolved[self.active_index]['force']
        elif not self.multiple and self.start <= t + 1e-9 < self.start + self.duration:
            forces[1] = self.force
        wrenches = np.array([point_wrench(f, p, d.xipos[b]) for f, p, b in zip(forces, points, self.body_ids)])
        d.xfrc_applied[:] = 0
        for b, wrench in zip(self.body_ids, wrenches):
            d.xfrc_applied[b] += wrench
        return forces, points, wrenches

    def metadata(self):
        return {"config": self.config, "noise_seed": self.seed, "body_ids": self.body_ids.copy(),
                "body_ids_vary":self.multiple,"sequence_seed":self.sequence_seed if self.multiple else None,
                "sequence_spec":self.sequence_spec,
                "pushes_cancelled_at_seconds":self.cancelled_at,
                "body_id_scope":"For sequences use per-step external_body_ids; this list is the last channel mapping" if self.multiple else "Fixed force-channel body IDs",
                "body_names": [self.base.model.body(b).name for b in self.body_ids],
                "channels": ["wind", "push"], "frame": "world XYZ; Z up, X walking forward",
                "point_local_metres": self.local, "force_hold_seconds": self.dt,
                "wind_model": "bounded OU horizontal force; cap/3 innovation scale, 0.5 s startup ramp",
                "scope": "physical forces; no observation noise or reference pose changes"}


class FallMonitor:
    """Physical diagnostic, separate from the original pose-error termination."""
    def __init__(self, base):
        self.base = base
        self.head = base.model.body("head_neck").id
        self.upper = base.model.body("thoracic1").id
        self.floor = base.model.geom("floor").id
        self.fall_geoms = {base.model.geom(name).id for name in ("r_pelvis", "l_pelvis", "sacrum", "skull")}
        self.low_since = None
        self.first = None

    def sample(self):
        d = self.base.data
        direction = d.xpos[self.upper] - d.xpos[self.base.pelvis_id]
        upright = float(direction[2] / max(np.linalg.norm(direction), 1e-12))
        contacts = [self.base.model.geom(c.geom2 if c.geom1 == self.floor else c.geom1).name
                    for c in d.contact if self.floor in (c.geom1, c.geom2)
                    and (c.geom1 in self.fall_geoms or c.geom2 in self.fall_geoms)]
        low = d.xpos[self.base.pelvis_id, 2] < .55 and upright < .5
        self.low_since = float(d.time) if low and self.low_since is None else self.low_since if low else None
        low_sustained = self.low_since is not None and d.time - self.low_since >= .24 - 1e-9
        if self.first is None and (contacts or low_sustained):
            self.first = {"event": "physical_fall", "time": float(d.time),
                          "criterion": "pelvis/sacrum/skull floor contact" if contacts else "low pelvis and tilted trunk for 0.24 s",
                          "contact_geoms": contacts}
        return {"trunk_upright_cosine": upright, "head_height": float(d.xpos[self.head, 2]),
                "fall_ground_contacts": contacts}
