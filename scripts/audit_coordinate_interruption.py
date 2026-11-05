"""Preserve an infrastructure-interrupted actor without evaluating or resuming it."""
import hashlib
import json
from pathlib import Path
import torch
from human_fly.stage0 import sha256


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(1024*1024):h.update(block)
    return h.hexdigest()


def main():
    root=Path('artifacts/recovery/prefix-coordinate-20261104');training=root/'training';archive=root/'supervision-interrupted-0'
    assert training.is_dir() and not archive.exists()
    assert not (training/'result.json').exists() and not (training/'failure.json').exists()
    events=[json.loads(s) for s in Path('artifacts/runtime/20261104T022920-3515825.jsonl').read_text().splitlines()]
    assert events[-1]['event']=='finish' and events[-1]['reason']=='supervision_error'
    assert any(e.get('event')=='error' and 'timed out after 3 seconds' in e['detail'] for e in events)
    history=[json.loads(s) for s in (training/'history.jsonl').read_text().splitlines()]
    assert history[-1]['steps']==40960 and history[-1]['collector_counters']['numerical_terminals']==0
    path=training/'checkpoint-0040960.pt';saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['step']==40960 and saved['updates']==10 and saved['trainer']=='native-prefix-coordinate-ppo-v1'
    actor=json.loads(Path('artifacts/verification/coordinate-actor-20261104/report.json').read_text())
    assert saved['initializer_sha256']==sha256(Path(actor['initializer']))==actor['initializer_sha256']
    initial=torch.load(actor['initializer'],map_location='cpu',weights_only=True)
    changed=[]
    for k,v in initial['state_dict'].items():
        assert torch.isfinite(saved['state_dict'][k]).all()
        if not torch.equal(v,saved['state_dict'][k]):changed.append(k)
    assert changed==['coordinate_decoder.weight'],changed
    differences=[]
    for old in (training/'source').glob('*.py'):
        current=Path('human_fly')/old.name
        if current.exists() and file_hash(current)!=file_hash(old):differences.append(old.name)
    assert differences==['runtime.py'],differences
    old_names={p.name for p in (training/'source').glob('*.py')}
    additions=[p.name for p in Path('human_fly').glob('*.py') if p.name not in old_names]
    assert additions==['process_telemetry.py'],additions
    before={str(p.relative_to(training)):file_hash(p) for p in training.rglob('*') if p.is_file()}
    checkpoint_hash=file_hash(path)
    training.rename(archive)
    after={str(p.relative_to(archive)):file_hash(p) for p in archive.rglob('*') if p.is_file()}
    assert before==after
    report={'reviewed':True,'interruption_reason':'supervision_error: three-second nvidia-smi XML timeout',
        'last_optimized_decisions':40960,'last_checkpoint_returned_decisions':saved['collector_resume']['returned_decisions'],
        'known_unoptimized_decisions_at_checkpoint':saved['collector_resume']['returned_decisions']-40960,
        'additional_unoptimized_physical_exposure':'Exposure beyond last checkpoint is not certified by a final collector report',
        'checkpoint':str(archive/path.name),'checkpoint_sha256':checkpoint_hash,'partial_actor_unselectable':True,
        'restart_from_initializer_only':True,'fresh_initializer_sha256':actor['initializer_sha256'],
        'relocated_from':str(training),'relocated_to':str(archive),'relocation_hashes_exact':True,'preserved_files':before,
        'learning_and_physics_source_unchanged':True,'changed_core_modules':differences,'added_core_modules':additions,
        'only_coordinate_head_changed':True,'scope':'Read-only partial checkpoint audit and archival; no actor evaluation or resume.'}
    (root/'interruption-review.json').write_text(json.dumps(report,indent=2)+'\n')
    pinpath=Path('configs/retained-controller.json');pin=json.loads(pinpath.read_text())
    if str(archive) not in pin['incomplete_unselectable_branches']:pin['incomplete_unselectable_branches'].append(str(archive))
    pinpath.write_text(json.dumps(pin,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='preserved_files'}),flush=True)


if __name__=='__main__':main()
