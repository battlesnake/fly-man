"""Report body-region action errors without using physical outcomes for selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.imitation import Student, load_demonstrations
from human_fly.stage0 import sha256


def main(args):
    torch.set_num_threads(2)
    audit = json.loads(Path('artifacts/verification/control-audit-20261029-2g/report.json').read_text())
    full_names = audit['rigs']['full']['actuators']
    leg_names = set(audit['rigs']['legs']['actuators'])
    legs = np.asarray([name in leg_names for name in full_names])
    student = Student(args.checkpoint,backend='compiled')
    x,y,provenance = load_demonstrations(args.data)
    squared,activation = torch.zeros(700),torch.zeros(700)
    with torch.no_grad():
        for start in range(0,len(x),32):
            target = y[start:start+32]
            prediction = student.policy(x[start:start+32])
            squared += (prediction-target).square().sum(0)
            activation += (torch.sigmoid(5*(prediction-.5))-torch.sigmoid(5*(target-.5))).square().sum(0)
    squared /= len(x); activation /= len(x)
    report = {'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha256(args.checkpoint),
              'data':str(args.data),'frames':len(x),'regions':{
                  name:{'actions':int(mask.sum()),'action_mse':float(squared[mask].mean()),
                        'activation_mse':float(activation[mask].mean())}
                  for name,mask in (('legs',legs),('upper_body',~legs))},
              'largest_activation_errors':[{'actuator':full_names[i],'activation_mse':float(activation[i]),
                                             'action_mse':float(squared[i])} for i in torch.argsort(activation,descending=True)[:20].tolist()]}
    with args.output.open('x') as out:
        json.dump(report,out,indent=2); out.write('\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('artifacts/imitation/fullbody-teacher-validation'))
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
