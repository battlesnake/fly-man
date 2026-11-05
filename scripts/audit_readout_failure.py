"""Decode the saved aborted run; no policy inference or physical stepping."""
import json
from pathlib import Path
import numpy as np
from human_fly.stage0 import load_components,sha256


def main():
    root=Path('artifacts/verification/readout-failure-20261102')
    root.mkdir(parents=True,exist_ok=False)
    faults=Path('artifacts/recovery/readout-correlated-20261102/training/faults')
    env,norm,_,_=load_components('zero',False,20,'full');base=env.unwrapped;m=base.model
    rows=[]
    try:
        for folder in sorted(faults.glob('event-*')):
            context=json.loads((folder/'failure-context.json').read_text())
            for phase in ('pre-invalid-state','invalid-state'):
                p=folder/(phase+'.npz')
                with np.load(p) as z:
                    for world in map(int,context['world_failures']):
                        pelvis=z['xpos'][world,base.pelvis_id]
                        upper=z['xpos'][world,m.body('thoracic1').id]
                        axis=upper-pelvis
                        row={'event':folder.name,'phase':phase,'world':world,'source_sha256':sha256(p),
                            'time':float(z['time'][world]),'overflow_bits':int(z['overflow'][world]),
                            'nefc':int(z['nefc'][world]),'contacts':int((z['contact_world']==world).sum()),
                            'cached_pelvis_world_m':pelvis.tolist(),
                            'cached_upright_cosine':float(axis[2]/np.linalg.norm(axis)),
                            'root_joint_positions':{m.joint(i).name:float(z['qpos'][world,m.jnt_qposadr[i]]) for i in range(6)},
                            'max_abs_speed':float(np.max(np.abs(z['qvel'][world]))),
                            'max_abs_acceleration':float(np.max(np.abs(z['qacc'][world]))),
                            'solver_niter':z['solver_niter'][world].tolist()}
                        if phase=='pre-invalid-state':
                            row['critic_tail']=z['critic_observation'][world,-36:].tolist()
                        rows.append(row)
    finally:norm.close()
    manifest=Path('artifacts/imitation/impact-corrections-v2-20261102-data/manifest.json')
    data=json.loads(manifest.read_text());counts={}
    for entry in data['episodes']:
        key='/'.join((entry['split'],entry['family'],entry['scenario']))
        counts[key]=counts.get(key,0)+entry['selected_rows']
    result={'rows':rows,'selected_teacher_rows':counts,'dataset_manifest_sha256':sha256(manifest),
        'overflow_decoding':{'512':'ITERATIONS, per pinned mujoco_warp/_src/types.py; not a contact-capacity flag'},
        'scope':'Saved endpoint cache inspection only; kinematics can lag integration by 2 ms. No replay, new recovery claim, or changed acceptance criteria.'}
    (root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
