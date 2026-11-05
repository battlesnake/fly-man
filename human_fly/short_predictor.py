"""Analysis-only fixed-horizon dynamics predictor; never a muscle actor."""
import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

ROOT=Path('artifacts/dynamics/short-predictor-20261105')
QUAL=Path('artifacts/verification/short-predictor-20261105')
DATA=Path('artifacts/dynamics/transition-audit-20261105')
VERSION='short-physical-predictor-v1'
TARGET=20000


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature(qpos,qvel,act,controls,force,force_body,representatives,body_ids):
    matrix=np.empty(9);mujoco.mju_quat2Mat(matrix,qpos[3:7])
    state=np.r_[qpos[2],matrix.reshape(3,3)[:,:2].reshape(-1),qpos[7:],qvel,act]
    assert state.shape==(871,) and controls.shape==(10,700)
    external=np.zeros((10,3,3))
    for index,body in enumerate(body_ids):external[:,index,:]=force*(force_body==body)[:,None]
    assert np.all((np.linalg.norm(force,axis=1)==0)|np.isin(force_body,body_ids))
    result=np.r_[state,controls[:,representatives].reshape(-1),external.reshape(-1)].astype(np.float32)
    assert result.shape==(2341,) and np.isfinite(result).all()
    return result


def dataset():
    report=json.loads((DATA/'report.json').read_text())
    assert report['passed'] and report['completed'] and report['transitions']==9952 and report['validation_seeds']==[24,25,32]
    assert not (DATA/'failure.json').exists()
    assert digest('scripts/audit_shadow_transitions.py')==report['source_sha256']
    body=Path('artifacts/verification/free-root-20261104/model.mjb');assert digest(body)==report['body_sha256']
    model=mujoco.MjModel.from_binary_path(str(body));view=mujoco.MjData(model)
    feet=[model.body('calcn_'+s).id for s in ('r','l')]
    bodies=[model.body(s).id for s in ('humerus_r','humerus_l','thoracic1')]
    groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'];assert len(groups)==138
    reps=np.array([g[0] for g in groups]);mapping=np.empty(700,dtype=int)
    for i,g in enumerate(groups):mapping[g]=i
    assert sorted(x for g in groups for x in g)==list(range(700))
    rows={split:dict(x=[],y=[],baseline=[],seed=[],stratum=[],episode=[],index=[]) for split in ('fit','validation')}
    invariance=0
    for episode,e in enumerate(report['episodes']):
        assert digest(e['archive'])==e['archive_sha256'] and digest(e['source'])==e['source_sha256']
        assert e['split']==('validation' if e['seed'] in report['validation_seeds'] else 'fit')
        with np.load(e['archive']) as saved:a={k:saved[k].copy() for k in saved.files}
        np.testing.assert_array_equal(a['controls'],a['controls'][:,reps][:,mapping])
        for i in range(e['transitions']-9):
            if not a['prefall'][i+10]:continue
            x=feature(a['qpos'][i],a['qvel'][i],a['act'][i],a['controls'][i:i+10],a['force'][i:i+10],a['force_body'][i:i+10],reps,bodies)
            if i==0:
                shifted=a['qpos'][i].copy();shifted[:2]+=[3.,-2.]
                np.testing.assert_array_equal(x,feature(shifted,a['qvel'][i],a['act'][i],a['controls'][i:i+10],a['force'][i:i+10],a['force_body'][i:i+10],reps,bodies))
                invariance+=1
            y=np.r_[(a['heel_positions'][i+10]-a['heel_positions'][i]).reshape(-1),a['qvel'][i+10,:3]-a['qvel'][i,:3]]
            q=a['qpos'][i].copy();mujoco.mj_integratePos(model,q,a['qvel'][i],.2)
            view.qpos[:]=q;mujoco.mj_kinematics(model,view)
            baseline=np.r_[(view.xpos[feet]-a['heel_positions'][i]).reshape(-1),np.zeros(3)]
            values=dict(x=x,y=y.astype(np.float32),baseline=baseline.astype(np.float32),seed=e['seed'],stratum=a['stratum'][i],episode=episode,index=i)
            for key,value in values.items():rows[e['split']][key].append(value)
    for split in rows:rows[split]={k:np.asarray(v) for k,v in rows[split].items()}
    assert invariance==40
    assert not set(rows['fit']['seed']) & set(rows['validation']['seed'])
    # Double precision statistics, fitting rows only; preserve float32 use.
    norms={}
    for key in ('x','y'):
        array=rows['fit'][key].astype(np.float64)
        norms[key+'_mean']=array.mean(0).astype(np.float32)
        norms[key+'_std']=np.maximum(array.std(0),.01).astype(np.float32)
    for split in rows:
        rows[split]['raw_x']=rows[split]['x'].copy();rows[split]['raw_y']=rows[split]['y'].copy()
        for key in ('x','y'):rows[split][key]=((rows[split][key]-norms[key+'_mean'])/norms[key+'_std']).astype(np.float32)
    metadata=dict(report_sha256=digest(DATA/'report.json'),group_sha256=digest('configs/fullbody-muscle-groups.json'),
                  windows={split:len(rows[split]['x']) for split in rows},translation_checks=invariance,
                  fit_seeds=sorted(set(rows['fit']['seed'].tolist())),validation_seeds=sorted(set(rows['validation']['seed'].tolist())))
    return rows,norms,metadata


class ShortPredictor:
    def __init__(self,rows,norms,metadata):
        assert torch.__version__=='2.10.0+cpu' and torch.version.cuda is None
        self.rows=rows;self.norms=norms;self.metadata=metadata;self.updates=0
        self.models=[];self.optimizers=[];self.generators=[]
        for seed in (56001,56002,56003):
            torch.manual_seed(seed)
            model=nn.Sequential(nn.Linear(2341,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,9))
            self.models.append(model);self.optimizers.append(torch.optim.Adam(model.parameters(),lr=3e-4))
            self.generators.append(torch.Generator().manual_seed(seed+100))
        self.x=torch.from_numpy(rows['fit']['x']);self.y=torch.from_numpy(rows['fit']['y'])

    def update(self):
        if self.updates>=TARGET:raise ValueError('Fixed prediction endpoint complete')
        losses=[]
        for model,optimizer,generator in zip(self.models,self.optimizers,self.generators):
            indices=torch.randint(len(self.x),(64,),generator=generator)
            loss=(model(self.x[indices])-self.y[indices]).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite prediction loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();losses.append(float(loss.detach()))
        self.updates+=1
        return dict(iteration=self.updates,member_updates=3*self.updates,member_mse=losses)

    def checkpoint(self):
        return dict(algorithm=VERSION,target=TARGET,updates=self.updates,
            models=[copy.deepcopy(m.state_dict()) for m in self.models],
            optimizers=[copy.deepcopy(o.state_dict()) for o in self.optimizers],
            generators=[g.get_state().clone() for g in self.generators],torch_rng=torch.get_rng_state().clone(),
            norms={k:torch.from_numpy(v.copy()) for k,v in self.norms.items()},metadata=copy.deepcopy(self.metadata),fit_device='cpu')

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('target')!=TARGET or saved.get('fit_device')!='cpu' or saved.get('metadata')!=self.metadata:
            raise ValueError('Changed prediction method/data/device')
        if not 0<=saved['updates']<=TARGET:raise ValueError('Invalid prediction update counter')
        if any(len(saved[k])!=3 for k in ('models','optimizers','generators')):
            raise ValueError('Incomplete prediction ensemble')
        for key,value in self.norms.items():
            if not torch.equal(saved['norms'][key],torch.from_numpy(value)):raise ValueError('Changed normalization')
        for model,optimizer,generator,m,o,g in zip(self.models,self.optimizers,self.generators,saved['models'],saved['optimizers'],saved['generators']):
            model.load_state_dict(m);optimizer.load_state_dict(o);generator.set_state(g)
        torch.set_rng_state(saved['torch_rng']);self.updates=saved['updates']
