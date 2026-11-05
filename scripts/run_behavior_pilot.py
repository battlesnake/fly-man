"""One bounded GPU recovery branch followed by canonical CPU development gates."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

from human_fly.runtime import ZONE
from human_fly.balance import stable


p=argparse.ArgumentParser()
p.add_argument('--scope',choices=('all','decoder'),required=True)
p.add_argument('--learning-rate',required=True)
p.add_argument('--steps',type=int,default=16384)
p.add_argument('--seed',type=int,default=731)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--checkpoint',default='artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
p.add_argument('--warmup',type=int,default=4)
p.add_argument('--behavior-weight',default='1')
p.add_argument('--reward-scale',default='1')
args=p.parse_args()
prep=Path('artifacts/fullbody/curriculum-preparation-20261031')
assert json.loads((prep/'learning-check.json').read_text())['passed']
args.output.mkdir(parents=True,exist_ok=False)
cuda='/home/mark/tmp/human-fly/venv-cuda/bin/python'
cpu=str(Path.cwd()/'.venv/bin/python')  # Preserve venv path, not its system-Python symlink target.
def run(name,command):
    print(json.dumps({'stage':name,'started':datetime.now(ZONE).isoformat()}),flush=True)
    with (args.output/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)

training=args.output/'training'
run('training',[cuda,'-u','-B','-m','human_fly.ppo','--checkpoint',args.checkpoint,
    '--output',str(training),'--device','cuda:0','--actor-scope',args.scope,
    '--steps',str(args.steps),'--rollout','1024','--batch','64','--epochs','3',
    '--learning-rate',args.learning_rate,'--std','.005','--target-kl','.03',
    '--anchor-weight','0','--behavior-data',str(prep/'behavior-anchor.npz'),
    '--behavior-weight',args.behavior_weight,'--behavior-std','.01',
    '--calm-probability','.5','--critic-warmup-updates',str(args.warmup),
    '--gamma','.995','--gae-lambda','.98','--horizon','16',
    '--reward-scale',args.reward_scale,
    '--disturbances','configs/fullbody-curriculum-small.json',
    '--save-every','4','--seconds','650','--seed',str(args.seed),
    '--invalid-dynamics','terminal','--max-invalid-episodes','3','--max-generalized-speed','1000'])
trained=json.loads((training/'result.json').read_text())
checkpoint=trained['checkpoint']
parameter_command=[cpu,'-B','-m','scripts.check_behavior_update','--parent',args.checkpoint,
    '--checkpoint',checkpoint,'--behavior-data',str(prep/'behavior-anchor.npz'),
    '--scope',args.scope,'--output',str(args.output/'parameter-check.json')]
if args.warmup==4:
    parameter_command+=['--warmup-checkpoint',str(training/'checkpoint-0004096.pt')]
run('parameter-check',parameter_command)
evaluation=args.output/'development'
run('development',[cpu,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output',str(evaluation),'--scenarios','configs/fullbody-curriculum-calibration.json',
    '--only','calm','sequence-0.1','--seeds','100','101','102','103','104','105',
    '--cycles','20','--max-steps','800'])
run('native-validation',[cpu,'-B','-m','scripts.validate_balance',str(evaluation)])
run('sequence-analysis',[cpu,'-B','-m','scripts.analyze_push_sequence',str(evaluation)])
baseline=json.loads((prep/'calibration/summary.json').read_text())
candidate=json.loads((evaluation/'summary.json').read_text())
def survived(row): return row['trials']-row['falls']-row['invalid']
calm=candidate['calm'];sequence=candidate['sequence-0.1']
calm_pass=not calm['invalid'] and survived(calm)>=survived(baseline['calm']) and calm['mean_pre_fall_seconds']>=baseline['calm']['mean_pre_fall_seconds']-.25
sequence_pass=not sequence['invalid'] and (survived(sequence)>survived(baseline['sequence-0.1']) or sequence['mean_pre_fall_seconds']>=baseline['sequence-0.1']['mean_pre_fall_seconds']+.5)
def motion(root,scenario):
    velocities=[];bands=[]
    for file in (root/scenario).glob('seed-*/metrics.json'):
        m=json.loads(file.read_text());end=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
        rows=[r for r in json.loads((file.parent/'telemetry.json').read_text()) if r['time']<end]
        velocities.append(sum(r['balance']['com_velocity_world'][0] for r in rows)/len(rows))
        bands.append(sum(stable(r['balance']) for r in rows)/len(rows))
    return {'mean_episode_forward_speed':sum(velocities)/len(velocities),
            'mean_episode_stable_fraction':sum(bands)/len(bands)}
motion_report={s:{'baseline':motion(prep/'calibration',s),'candidate':motion(evaluation,s)} for s in candidate}
motion_pass=all(.75<=m['candidate']['mean_episode_forward_speed']<=1.25 and
                m['candidate']['mean_episode_stable_fraction']>=m['baseline']['mean_episode_stable_fraction']-.05
                for m in motion_report.values())
report={'created_at':datetime.now(ZONE).isoformat(),'checkpoint':checkpoint,'training':trained,
        'baseline':{k:baseline[k] for k in candidate},'candidate':candidate,
        'calm_gate':calm_pass,'sequence_gate':sequence_pass,'motion_gate':motion_pass,'motion':motion_report,
        'screening_passed':calm_pass and sequence_pass and motion_pass,
        'scope':'Six common development starts; passing screens a branch for broader evaluation, not final-test promotion.'}
(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
