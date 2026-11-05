"""Measure whether sampled readout changes mostly shift commands across all states."""
import argparse
import json
from pathlib import Path
import shutil
import torch
from human_fly.behavior_anchor import load_behavior_anchor
from human_fly.imitation import Student
from human_fly.parameter_search import calibrated_delta,readout_commands
from human_fly.stage0 import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,default=Path('artifacts/recovery/readout-search-20261101/training'))
    p.add_argument('--output',type=Path,default=Path('artifacts/verification/readout-directions-20261101'))
    args=p.parse_args();torch.set_num_threads(2)
    manifest=json.loads((args.training/'manifest.json').read_text());parent=manifest['parent']
    checkpoint=Path(parent['checkpoint']);anchor=Path(parent['behavior_anchor']['path'])
    assert sha256(checkpoint)==parent['checkpoint_sha256']
    assert sha256(anchor)==parent['behavior_anchor']['sha256']
    policy=Student(checkpoint,backend='compiled').policy
    observations,actions,_=load_behavior_anchor(anchor,policy.config['observation_dim'],700)
    features=[]
    hook=policy.decoder.register_forward_pre_hook(lambda module,inputs:features.append(inputs[0].detach().clone()))
    with torch.no_grad():
        for batch in observations.split(128):policy.latent_actions(batch)
    hook.remove();features=torch.cat(features);mean=features.mean(0)
    parameters=[policy.decoder.weight.detach(),policy.decoder.bias.detach()]
    with torch.no_grad():error=float((policy.expand_actions(readout_commands(features,parameters))-actions).abs().max())
    assert error<1e-5
    def measure(change):
        energy=float(change.square().mean())
        mean_energy=float(change.mean(0).square().mean())
        return {'command_rms':energy**.5,'mean_shift_energy_fraction':mean_energy/energy,
                'state_varying_rms':max(0,energy-mean_energy)**.5}
    rows=[]
    with torch.no_grad():
        for file in sorted(args.training.glob('i*-direction-*.pt')):
            saved=torch.load(file,map_location='cpu',weights_only=True)
            center,delta=saved['center'],saved['delta'];before=readout_commands(features,center)
            positive=readout_commands(features,[a+b for a,b in zip(center,delta)])-before
            target=float(positive.square().mean().sqrt())
            # This only studies an alternative direction; it does not run physics
            # or create a trained checkpoint. Remove its mean preactivation shift.
            centered=calibrated_delta(features,center,[delta[0],-(delta[0]@mean)],target)
            alternative=readout_commands(features,[a+b for a,b in zip(center,centered)])-before
            linear_mean=(features@centered[0].T+centered[1]).mean(0)
            rows.append({'direction_file':str(file),'direction_sha256':sha256(file),
                         'original':measure(positive),'mean_centered':measure(alternative),
                         'centered_max_mean_preactivation_shift':float(linear_mean.abs().max())})
    assert rows
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.output/Path(__file__).name)
    report={'parent_checkpoint_sha256':sha256(checkpoint),'anchor_sha256':sha256(anchor),
            'anchor_rows':len(features),'cached_feature_max_action_error':error,'directions':rows,
            'scope':'Offline positive-direction action decomposition on parent training states. Mean-centering is an untested search variation; no claim about physical performance, improved recovery or generalization.'}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'directions':len(rows),'mean_original_shift_fraction':sum(r['original']['mean_shift_energy_fraction'] for r in rows)/len(rows),
                     'mean_centered_shift_fraction':sum(r['mean_centered']['mean_shift_energy_fraction'] for r in rows)/len(rows)}))


if __name__=='__main__':main()
