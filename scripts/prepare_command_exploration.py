"""Training-only residual covariance; no policy fitting or physical simulation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.exploration import CommandGaussian
from human_fly.stage0 import sha256


def main():
    root=Path('artifacts/verification/command-exploration-20261102');root.mkdir(parents=True,exist_ok=False)
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu';torch.set_num_threads(2)
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_exploration.py','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    selected=json.loads(Path('configs/retained-controller.json').read_text());parent=Path(selected['checkpoint'])
    assert sha256(parent)==selected['checkpoint_sha256']
    data=Path('artifacts/imitation/impact-corrections-v2-20261102-data/dataset.npz')
    metadata=json.loads(data.with_name('manifest.json').read_text());assert sha256(data)==metadata['dataset_sha256']
    policy=checkpoint_policy(torch.load(parent,map_location='cpu',weights_only=True),backend='compiled')
    residual=[]
    with np.load(data) as archive,torch.no_grad():
        for family in ('train_correction','train_impulse'):
            x=torch.from_numpy(archive[family+'_observations'][:,:3601].copy());target=archive[family+'_commands']
            prediction=torch.cat([policy.latent_actions(x[i:i+32]) for i in range(0,len(x),32)]).numpy()
            residual.append(target.astype(float)-prediction)
    residual=np.concatenate(residual);assert residual.shape==(1126,138)
    _,singular,vh=np.linalg.svd(residual,full_matrices=False)
    basis=vh[:16].T*singular[:16];row_norm=np.linalg.norm(basis,axis=1,keepdims=True)
    assert row_norm.min()>1e-10
    basis/=row_norm;correlation=.25*np.eye(138)+.75*(basis@basis.T)
    covariance=(.02**2*correlation).astype(np.float32)
    np.testing.assert_allclose(np.diag(covariance),.02**2,rtol=1e-6)
    eigen=np.linalg.eigvalsh(covariance.astype(float));assert eigen.min()>0 and eigen[-1]/eigen[0]<1000
    gaussian=CommandGaussian(torch.from_numpy(covariance));generator=torch.Generator().manual_seed(2980)
    draws=gaussian.sample(torch.zeros(20000,138),generator)
    empirical=torch.cov(draws.T).numpy()
    assert np.max(np.abs(np.diag(empirical)/np.diag(covariance)-1))<.05
    torch.save({'covariance':torch.from_numpy(covariance),'basis':torch.from_numpy(basis.astype(np.float32)),
        'dataset_sha256':sha256(data),'parent_sha256':sha256(parent)},root/'covariance.pt')
    report={'passed':True,'fitting_rows':1126,'command_dimension':138,'basis_dimension':16,
        'source_sha256':sha256(data),'parent_sha256':sha256(parent),'covariance_sha256':sha256(root/'covariance.pt'),
        'marginal_std':.02,'trace_variance':float(np.trace(covariance)),
        'condition_number':float(eigen[-1]/eigen[0]),'leading_residual_energy_fraction':float(np.sum(singular[:16]**2)/np.sum(singular**2)),
        'max_empirical_diagonal_relative_error':float(np.max(np.abs(np.diag(empirical)/np.diag(covariance)-1))),
        'scope':'Offline training-exploration preparation only; not a learned controller or recovery result.'}
    shutil.copy2(__file__,root/Path(__file__).name)
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
