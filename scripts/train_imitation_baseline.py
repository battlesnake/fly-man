"""One config-driven fresh MLP fit with resumable full-partition diagnostics.

Admission is separate: this driver does not grant daytime CUDA permission.
All ordinary-deadline state includes optimizer/RNG and diagnostic cursors.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import time
import traceback
import torch
from human_fly.common_data_packing import digest
from human_fly.imitation_baseline import load_data, make_learner, evaluate, SPLIT
from human_fly.imitation_loss_pass import LossPass
from human_fly.pacing import CudaPacer
from human_fly.cuda import configure_allocator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--seconds',type=float,default=1200)
    args=p.parse_args()
    config=json.loads(args.config.read_text()); config_sha=digest(args.config)
    maximum=8*3600 if config['device']=='cpu' else 1500
    if not 30<=args.seconds<=maximum: raise ValueError('Bound the worker')
    from human_fly.runtime import own_cgroup
    own_cgroup()
    if config['version']!='fresh-imitation-mlp-v1' or not config['declared_before_training']:
        raise ValueError('Require prospective fresh fit')
    for path,h in config['source_sha256'].items():
        if digest(path)!=h: raise ValueError('Changed declared source: '+path)
    for path,h in config['pause_sha256'].items():
        if digest(path)!=h: raise ValueError('Pause or hold changed')
    if digest(SPLIT/'report.json')!=config['split_sha256']: raise ValueError('Split changed')
    verified_path=Path(config['integration_verified'])
    if digest(verified_path)!=config['integration_verified_sha256'] or not json.loads(verified_path.read_text())['passed']:
        raise ValueError('Missing integration admission')
    if float(os.environ.get('HUMAN_FLY_JOB_DEADLINE_EPOCH',time.time()+args.seconds))-time.time()<120 and args.seconds>=120:
        args.output.mkdir(parents=True,exist_ok=False)
        (args.output/'queue-expired.json').write_text(json.dumps(dict(work_ran=False,reason='Less than120 seconds remain before absolute shutdown; no weights loaded'))+'\n')
        return
    if args.resume:
        prior=json.loads((args.resume.parent/'result.json').read_text())
        if prior['complete'] or prior['reason']!='ordinary-deadline' or prior['config_sha256']!=config_sha or digest(args.resume)!=prior['checkpoint_sha256']:
            raise ValueError('Only normal fixed-endpoint continuation')
    else:
        # Exclusive claim prevents a second fresh initialization for this config.
        claim=args.config.with_suffix('.started.json')
        with claim.open('x') as f: json.dump(dict(config_sha256=config_sha,output=str(args.output)),f)
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,config_sha256=config_sha,reason='initializing',physical_decisions=0,teacher_queries=0)
    started=time.monotonic(); learner=None
    def interrupted(signum,_): raise InterruptedError(f'Signal {signum}; not a normal deadline')
    signal.signal(signal.SIGTERM,interrupted)
    def save(progress):
        pending=args.output/'checkpoint.pending'; final=args.output/'checkpoint.pt'
        torch.save(dict(config_sha256=config_sha,learner=learner.checkpoint(),diagnostics=progress),pending)
        with pending.open('rb') as f: os.fsync(f.fileno())
        pending.replace(final)
        return digest(final)
    try:
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        device=config['device']
        pacer=CudaPacer(torch,device)
        if device=='cuda:0':
            if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8': raise ValueError('Require deterministic CUDA workspace')
            report['allocator']=configure_allocator(torch,1_000_000_000)
            torch.backends.cuda.matmul.allow_tf32=False
        elif device!='cpu': raise ValueError('Unknown device')
        spec,raw,target=load_data()
        from contextlib import nullcontext
        with pacer.block() if pacer.enabled else nullcontext():
            learner=make_learner(spec,raw,target,seed=config['seed'],device=device,pacer=pacer)
        progress=dict(finished=[],active=None)
        if args.resume:
            saved=torch.load(args.resume,weights_only=True)
            if saved['config_sha256']!=config_sha: raise ValueError('Wrong resume config')
            learner.restore(saved['learner']); progress=saved['diagnostics']
        deadline=min(started+args.seconds,time.monotonic()+max(0,float(os.environ.get('HUMAN_FLY_JOB_DEADLINE_EPOCH',time.time()+args.seconds))-time.time()))
        checkpoints=set(config['evaluate_updates'])
        if 0 not in checkpoints or config['target_updates'] not in checkpoints: raise ValueError('Require initial and endpoint diagnostics')
        last_saved=time.monotonic()
        with (args.output/'metrics.jsonl').open('x') as log:
            while time.monotonic()<deadline-15:
                u=learner.updates
                pending=[part for part in ('train','validation') if [u,part] not in progress['finished']]
                if u in checkpoints and pending:
                    part=pending[0]; rows=spec['partitions'][part]
                    # Model identity is fixed by config and exact optimizer update;
                    # checkpoint bytes bind it across worker continuations.
                    identity=f'{config_sha}:update:{u}'
                    active=progress['active']
                    if active is not None and (active['update']!=u or active['partition']!=part): raise ValueError('Diagnostic cursor mismatch')
                    loss=LossPass(rows,identity,None if active is None else active['state'])
                    block=rows[loss.cursor:loss.cursor+4]
                    result=evaluate(learner.actor,raw,target,block,chunk=32,pacer=pacer)
                    loss.add(loss.cursor,block,result)
                    progress['active']=dict(update=u,partition=part,state=loss.snapshot())
                    if loss.cursor==len(rows):
                        output=dict(update=u,partition=part,**loss.report())
                        (args.output/f'loss-{u}-{part}.json').write_text(json.dumps(output,indent=2)+'\n')
                        progress['finished'].append([u,part]); progress['active']=None
                elif u==config['target_updates']:
                    report['complete']=True; break
                elif u>config['target_updates']: raise ValueError('Endpoint overshoot')
                else:
                    metrics=learner.update()
                    if learner.updates%128==0:
                        log.write(json.dumps({k:v for k,v in metrics.items() if k!='selections'})+'\n');log.flush()
                if time.monotonic()-last_saved>=60:
                    save(progress);last_saved=time.monotonic()
            report.update(reason='fixed-endpoint' if report['complete'] else 'ordinary-deadline',
                updates=learner.updates,target_frames=learner.target_frames,diagnostics=progress,
                checkpoint_sha256=save(progress),pacing=pacer.report())
    except BaseException as e:
        report.update(reason='failed-or-signalled',error=repr(e),traceback=traceback.format_exc());raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        path='failure.json' if report['reason']=='failed-or-signalled' else 'result.json'
        (args.output/path).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
