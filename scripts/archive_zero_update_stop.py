"""Preserve the telemetry-interrupted launch after proving no learning occurred."""
import json
from pathlib import Path
import torch
from human_fly.stage0 import sha256


def main():
    root=Path('artifacts/recovery/prefix-long-credit-20261103')
    source=root/'training';destination=root/'supervision-interrupted-0'
    assert not destination.exists() and not (source/'result.json').exists() and not (source/'failure.json').exists()
    runtime=Path('artifacts/runtime/20261103T220615-3378423.jsonl')
    events=[json.loads(line) for line in runtime.read_text().splitlines()]
    assert events[-1]['event']=='finish' and events[-1]['reason']=='supervision_error'
    assert any(e['event']=='error' and 'nvidia-smi' in e['detail'] and 'timed out' in e['detail'] for e in events)
    assert not (source/'history.jsonl').read_text().strip()
    checkpoint=source/'checkpoint-0000000.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['step']==saved['updates']==0
    assert not saved['actor_optimizer']['state'] and not saved['value_optimizer']['state']
    assert saved['trainer']=='native-prefix-long-credit-ppo-v1'
    initializer=Path('artifacts/verification/stability-actor-20261103/initializer.pt')
    assert sha256(initializer)=='c666d941117e0392bc22216900f81b82dd0a70694be67fb34ab3e06bedfc5d43'
    parent=torch.load(initializer,map_location='cpu',weights_only=True)
    assert saved['state_dict'].keys()==parent['state_dict'].keys()
    for key,value in saved['state_dict'].items():assert torch.equal(value,parent['state_dict'][key]),key
    receipt={'optimized_decisions':0,'updates':0,'actor_and_value_optimizer_states_empty':True,
        'actor_exact_initializer':True,'initializer_sha256':sha256(initializer),'checkpoint_sha256':sha256(checkpoint),
        'collector_counters':saved['collector_resume'],'runtime':str(runtime),
        'original_path':str(source),'preserved_path':str(destination),
        'scope':'Infrastructure interruption before learning, not a failed trained model. Archive original bytes and restart the same declared endpoint fresh; do not resume an intermediate actor. Original embedded paths are preserved in the archived metadata.'}
    source.rename(destination)
    (root/'zero-update-interruption.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
