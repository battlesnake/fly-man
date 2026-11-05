"""Local graph-input command capacity on fixed teacher-data rows, not recovery."""
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256


def main():
    root=Path('artifacts/verification/impact-capacity-20261102');root.mkdir(parents=True,exist_ok=False)
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu'
    torch.set_num_threads(2);torch.manual_seed(2972)
    data=Path('artifacts/imitation/impact-corrections-v2-20261102-data/dataset.npz')
    init=Path(json.loads(Path('artifacts/verification/impact-actor-20261102/report.json').read_text())['initializer'])
    fit=Path(json.loads(Path('artifacts/recovery/impact-supervised-20261102/training/result.json').read_text())['checkpoint'])
    parent=checkpoint_policy(torch.load(init,map_location='cpu',weights_only=True),backend='compiled')
    learned=checkpoint_policy(torch.load(fit,map_location='cpu',weights_only=True),backend='compiled')
    for p in parent.parameters():p.requires_grad_(False)
    archive=dict(np.load(data));results=[];started=time.monotonic()
    families=('train_correction','train_impulse','validation_correction','validation_impulse')
    for family in families:
        x=archive[family+'_observations'];y=archive[family+'_commands']
        for index in (len(x)//3,2*len(x)//3):
            observation=torch.from_numpy(x[index:index+1]);target=y[index].astype(float)
            def command(offset):
                handle=parent.encoder.register_forward_hook(lambda module,args,output:output+offset)
                try:return parent.latent_actions(observation).flatten()
                finally:handle.remove()
            zero=torch.zeros(parent.config['inputs'])
            with torch.no_grad():
                base=command(zero).numpy().astype(float)
                fitted=learned.latent_actions(observation).flatten().numpy().astype(float)
            jac=torch.autograd.functional.jacobian(command,zero,vectorize=False).numpy().astype(float)
            directions=torch.randn(3,len(zero));directions/=directions.norm(dim=1,keepdim=True)
            finite_errors=[]
            with torch.no_grad():
                for direction in directions:
                    numeric=((command(.002*direction)-command(-.002*direction))/.004).numpy()
                    analytic=jac@direction.numpy();error=float(np.max(np.abs(numeric-analytic)))
                    assert error<.002,(family,index,error);finite_errors.append(error)
            u,s,vh=np.linalg.svd(jac,full_matrices=False);residual=target-base
            projected=u[:,s>s[0]*1e-6]@(u[:,s>s[0]*1e-6].T@residual)
            probes=[]
            for ridge in (.01,.001):
                offset=vh.T@((s/(s*s+(ridge*s[0])**2))*(u.T@residual))
                for limit in (.01,.03,.1):
                    bounded=offset*min(1.,limit/max(float(np.max(np.abs(offset))),1e-12))
                    with torch.no_grad():actual=command(torch.tensor(bounded,dtype=torch.float32)).numpy()
                    probes.append({'relative_ridge':ridge,'maximum_coordinate':limit,
                        'actual_command_mse':float(np.mean((actual-target)**2)),
                        'linear_predicted_mse':float(np.mean((base+jac@bounded-target)**2)),
                        'offset_norm':float(np.linalg.norm(bounded))})
            row={'family':family,'row':index,'baseline_mse':float(np.mean(residual**2)),
                'fitted_mse':float(np.mean((fitted-target)**2)),'jacobian_rank_relative_1e6':int(sum(s>s[0]*1e-6)),
                'singular_max':float(s[0]),'singular_min':float(s[-1]),
                'local_unrepresented_mse':float(np.mean((residual-projected)**2)),
                'finite_difference_max_absolute_error':max(finite_errors),'oracle_input_probes':probes}
            results.append(row);print(json.dumps(row),flush=True)
    (root/'report.json').write_text(json.dumps({'passed':True,'rows':results,'elapsed_seconds':time.monotonic()-started,
        'dataset_sha256':sha256(data),'initializer_sha256':sha256(init),'fit_sha256':sha256(fit),
        'scope':'Local oracle diagnostic only; not learned actions or physical recovery.'},indent=2)+'\n')


if __name__=='__main__':main()
