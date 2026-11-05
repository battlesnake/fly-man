"""Project the learned full-body readout onto the released teacher's muscle groups."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import torch

from human_fly.imitation import checkpoint_policy, evaluate, load_datasets
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256, teacher_paths


def main(args):
    torch.set_num_threads(2)
    specification = ROOT/'configs/fullbody-muscle-groups.json'
    grouping = json.loads(specification.read_text())
    teacher,config = teacher_paths('full')
    assert sha256(teacher/config)==grouping['source_config_sha256']
    groups = grouping['groups']
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if saved.get('algorithm','imitation')!='imitation' or saved['config'].get('muscle_groups'):
        raise ValueError('Project an ungrouped imitation checkpoint once')
    # Validate all collected teacher labels, including disturbed queried states.
    x,y,provenance = load_datasets(args.data)
    difference = max(float((y[:,members]-y[:,members[0],None]).abs().max()) for members in groups)
    if difference != 0.:
        raise ValueError('Teacher labels have within-group variation; exact grouping needs reassessment')
    del x,y
    validation_x,validation_y,_ = load_datasets([ROOT/'artifacts/imitation/fullbody-teacher-validation'])
    validation_difference = max(float((validation_y[:,members]-validation_y[:,members[0],None]).abs().max()) for members in groups)
    if validation_difference != 0.:
        raise ValueError('Development teacher labels do not match the configured grouping')
    old_policy = checkpoint_policy(saved,backend='compiled')
    old_error = evaluate(old_policy,validation_x,validation_y)
    del old_policy
    converted = dict(saved)
    converted['config'] = {**saved['config'],'muscle_groups':groups,'backend':'compiled'}
    converted['state_dict'] = dict(saved['state_dict'])
    for key in ('decoder.weight','decoder.bias'):
        converted['state_dict'][key] = torch.stack([saved['state_dict'][key][members].mean(0) for members in groups])
    policy = checkpoint_policy(converted,backend='compiled')
    new_error = evaluate(policy,validation_x,validation_y)
    converted['optimizer'] = torch.optim.Adam(policy.parameters(),lr=1e-4).state_dict()
    converted['leg_loss_share'] = None
    converted['projection_parent'] = str(args.checkpoint)
    converted['optimizer_reset_reason'] = 'Decoder shape changed from 700 independent muscle channels to 138 teacher groups'
    args.output.mkdir(parents=True,exist_ok=False)
    destination = args.output/f'checkpoint-{saved["step"]:06}.pt'
    torch.save(converted,destination)
    report = {'created_at':datetime.now(ZONE).isoformat(),'parent':str(args.checkpoint),
              'parent_sha256':sha256(args.checkpoint),'checkpoint':str(destination),
              'groups':len(groups),'physical_muscles':700,'label_rows':sum(p['steps'] for p in provenance),
              'maximum_within_group_teacher_action_difference':difference,
              'maximum_within_group_validation_action_difference':validation_difference,
              'before_validation':old_error,'after_projection_validation':new_error,
              'group_specification_sha256':sha256(specification),
              'initialization':'Average decoder weights/bias within each group; preserve encoder, node gains/biases and fixed connectome. Adam state reset; inherited update counter disclosed.',
              'scope':'A new constrained muscle interface. Physical walking/recovery must be measured separately.'}
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copy2(__file__,args.output/Path(__file__).name)
    shutil.copy2(specification,args.output/specification.name)
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,nargs='+',default=[ROOT/'artifacts/imitation/fullbody-teacher-train',ROOT/'artifacts/imitation/fullbody-queries-round1'])
    main(p.parse_args())
