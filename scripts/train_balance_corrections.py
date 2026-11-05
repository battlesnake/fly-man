"""Supervise only the verified balance projection; preserve the old gait network."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.behavior_anchor import actor_parameters, load_behavior_anchor
from human_fly.imitation import checkpoint_policy
from human_fly.pacing import CudaPacer
from human_fly.ppo import command_anchor_targets
from human_fly.runtime import ROOT
from human_fly.sensory import BALANCE_ACTOR_VERSION
from human_fly.stage0 import sha256

INITIAL = Path('artifacts/verification/balance-actor-20261102/native/initializer.pt')
ANCHOR = Path('artifacts/fullbody/balance-actor-behavior-20261102/behavior-anchor.npz')
QUALIFIED = Path('artifacts/fullbody/early-correction-20261102/qualified/manifest.json')


def dataset(groups):
    manifest = json.loads(QUALIFIED.read_text())
    parts = {'train': [], 'validation': []}; ledger = []
    for entry in manifest['episodes']:
        folder = Path(entry['path'])
        assert sha256(folder/'traces.npz') == entry['sha256']
        metrics = json.loads((folder/'metrics.json').read_text())
        source = Path(metrics['source_episode'])
        actual = json.loads((source/'metrics.json').read_text())
        assert actual['actor_balance_feature_version'] == BALANCE_ACTOR_VERSION
        assert actual['aligned_measurement_version'] == 'aligned-centroidal-v1'
        assert actual['correction']['physical_qualification'] and actual['correction']['useful_correction']
        assert sha256(source/'traces.npz') == metrics['source_trace_sha256']
        split = 'validation' if entry['seed'] == 643 else 'train'
        assert entry['seed'] in (640, 641, 643)
        with np.load(folder/'traces.npz') as a:
            mask = a['correction_window']
            assert mask.dtype == bool
            x = torch.from_numpy(a['policy_observation'][mask].astype(np.float32))
            y = command_anchor_targets(torch.from_numpy(a['expert_action'][mask].astype(np.float32)), groups)
        assert x.shape == (entry['correction_window_rows'], 3636)
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        parts[split].append((x, y))
        ledger.append({**entry, 'split': split})
    joined = {s: tuple(torch.cat([p[i] for p in v]) for i in (0, 1)) for s,v in parts.items()}
    assert len(joined['train'][0]) == 556 and len(joined['validation'][0]) == 448
    assert {e['seed'] for e in ledger if e['split'] == 'train'} == {640, 641}
    return joined, ledger


def loss(predicted, target):
    return (predicted-target).square().mean() + (torch.sigmoid(5*(predicted-.5))-torch.sigmoid(5*(target-.5))).square().mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, choices=(10,20,4096), required=True)
    p.add_argument('--device', choices=('cpu','cuda:0'), default='cpu')
    p.add_argument('--resume',type=Path)
    args = p.parse_args()
    assert os.environ.get('HUMAN_FLY_DEVICE') == args.device
    assert sha256(INITIAL) == '2b04b5d6ae095c88a0375b4275bbd766b04ad108611333c2197241cc611fe444'
    torch.set_num_threads(2); torch.manual_seed(914)
    rng = torch.Generator().manual_seed(915)
    pacer = CudaPacer(torch, args.device)
    allocator = None
    if args.device == 'cuda:0':
        from human_fly.cuda import configure_allocator
        allocator = configure_allocator(torch, limit_bytes=2_000_000_000)
    saved = torch.load(INITIAL, map_location='cpu', weights_only=True)
    resumed=torch.load(args.resume,map_location='cpu',weights_only=True) if args.resume else None
    if resumed:
        assert resumed['algorithm']=='supervised_balance_input'
        assert resumed['parent_checkpoint_sha256']==sha256(INITIAL)
        assert resumed['graph_sha256']==saved['graph_sha256'] and resumed['config']==saved['config']
        assert 0<resumed['step']<args.steps
        provenance=json.loads((args.resume.parent/'manifest.json').read_text())
        assert provenance['updates_requested']==args.steps or (args.steps==20 and provenance['updates_requested']==10)
        assert provenance['anchor_sha256']==sha256(ANCHOR) and provenance['qualified_manifest_sha256']==sha256(QUALIFIED)
    policy = checkpoint_policy(resumed or saved, 'compiled').to(args.device)
    params = actor_parameters(policy, 'balance_encoder')
    assert sum(p.numel() for p in params) == 35840
    if not resumed:assert torch.count_nonzero(policy.balance_encoder.weight) == 0
    groups = policy.config['muscle_groups']
    sets, ledger = dataset(groups)
    bx, by, anchor = load_behavior_anchor(ANCHOR, 3636, 700)
    assert anchor['checkpoint_sha256'] == sha256(INITIAL) and len(bx) == 4006
    by = command_anchor_targets(by, groups)
    tx, ty = sets['train']
    optimizer = torch.optim.Adam(params, lr=1e-5)
    start_step=0
    if resumed:
        optimizer.load_state_dict(resumed['optimizer'])
        rng.set_state(resumed['sampling_rng']);torch.set_rng_state(resumed['torch_rng'])
        if args.device=='cuda:0' and resumed.get('cuda_rng') is not None:torch.cuda.set_rng_state(resumed['cuda_rng'],0)
        start_step=resumed['step']
    args.output.mkdir(parents=True, exist_ok=False)
    for source in [Path(__file__), Path('ops/supervised-balance-pilot-20261102.md'), *Path('human_fly').glob('*.py')]:
        dest = args.output/'source_snapshot'/source.resolve().relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
    metadata = {'initializer':str(INITIAL), 'initializer_sha256':sha256(INITIAL),
        'parent_imitation_updates':300000, 'training_method':'supervised_balance_input',
        'trainable_scope':'balance_encoder', 'trainable_parameters':35840, 'seed':914,
        'updates_requested':args.steps, 'learning_rate':1e-5, 'correction_batch':16, 'anchor_batch':32,
        'anchor_weight':10., 'gradient_clip':1., 'policy_config':policy.config,
        'anchor':str(ANCHOR), 'anchor_sha256':sha256(ANCHOR), 'qualified_manifest_sha256':sha256(QUALIFIED),
        'episodes':ledger, 'device':args.device, 'allocator':allocator, 'pacing':pacer.report()}
    metadata['resume']={'path':str(args.resume),'sha256':sha256(args.resume),'step':start_step} if resumed else None
    if resumed:
        for key in ('episodes','anchor_weight','gradient_clip','learning_rate','seed','trainable_scope','correction_batch','anchor_batch'):
            assert metadata[key]==provenance[key], key
    (args.output/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    @torch.no_grad()
    def measure(x,y):
        errors = []
        for start in range(0,len(x),32):
            with pacer.block(): errors.append((policy.latent_actions(x[start:start+32].to(args.device))-y[start:start+32].to(args.device)).cpu())
        e = torch.cat(errors)
        return {'command_mse':float(e.square().mean()), 'maximum_absolute_command_error':float(e.abs().max()),
                'maximum_state_rms':float(e.square().mean(1).sqrt().max())}
    def frozen():
        for key,value in policy.state_dict().items():
            if key != 'balance_encoder.weight':
                assert torch.equal(value.cpu(),saved['state_dict'][key]), key
    history = []; started=time.perf_counter()
    with (args.output/'history.jsonl').open('x') as log:
        for step in range(start_step,args.steps+1):
            if time.time() >= float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH']):
                raise TimeoutError('Bounded balance-fit deadline reached')
            if step>start_step:
                ti=torch.randint(len(tx),(16,),generator=rng); bi=torch.randint(len(bx),(32,),generator=rng)
                with pacer.block():
                    optimizer.zero_grad(set_to_none=True)
                    objective=loss(policy.latent_actions(tx[ti].to(args.device)),ty[ti].to(args.device))
                    objective=objective+10*loss(policy.latent_actions(bx[bi].to(args.device)),by[bi].to(args.device))
                    assert torch.isfinite(objective)
                    objective.backward()
                    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(params,1.))
                    optimizer.step()
            if step % 512 == 0 or step in (start_step,args.steps):
                frozen()
                row={'step':step, 'seconds':time.perf_counter()-started,
                    'training':measure(tx,ty), 'validation':measure(*sets['validation']), 'anchor':measure(bx,by),
                    'balance_weight_norm':float(policy.balance_encoder.weight.detach().norm()), 'pacing':pacer.report()}
                history.append(row); log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row),flush=True)
                if step:
                    payload={'kind':'graph', 'algorithm':'supervised_balance_input', 'config':policy.config,
                        'state_dict':policy.state_dict(), 'step':step, 'graph_sha256':saved['graph_sha256'],
                        'optimizer':optimizer.state_dict(), 'sampling_rng':rng.get_state(), 'torch_rng':torch.get_rng_state(),
                        'cuda_rng':torch.cuda.get_rng_state(0) if args.device=='cuda:0' else None,
                        'parent_checkpoint_sha256':sha256(INITIAL), 'parent_imitation_updates':300000}
                    checkpoint=args.output/f'checkpoint-{step:06}.pt'; torch.save(payload,checkpoint)
    frozen()
    assert torch.count_nonzero(policy.balance_encoder.weight) > 0
    reloaded=checkpoint_policy(torch.load(checkpoint,map_location='cpu',weights_only=True),'compiled').to(args.device)
    with torch.no_grad(),pacer.block():
        a=policy.latent_actions(bx[:32].to(args.device)); b=reloaded.latent_actions(bx[:32].to(args.device))
        assert torch.equal(a,b)
    result={'steps':args.steps, 'checkpoint':str(checkpoint), 'checkpoint_sha256':sha256(checkpoint),
        'frozen_gait_state_bit_identical':True, 'reload_actions_bit_identical':True,
        'history':history, 'elapsed_seconds':time.perf_counter()-started,
        'scope':'Only new balance sensory weights fitted; no physical recovery or retention claim.'}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)


if __name__=='__main__':main()
