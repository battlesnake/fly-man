"""Recover missing anchor lineage from a verified interrupted-run manifest.

Writes a new checkpoint; never changes saved policy, optimizer or RNG tensors.
Only supports a direct continuation of the manifest's exact anchor initializer.
"""
import argparse
import json
from pathlib import Path
import torch
from human_fly.stage0 import sha256


def migrate(checkpoint, output):
    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    manifest_path = checkpoint.parent/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    anchor = manifest['behavior_anchor']
    parent = manifest['parent_checkpoint']
    assert manifest['behavior_weight'] > 0
    assert parent['sha256'] == anchor['checkpoint_sha256'] == sha256(Path(parent['path']))
    assert manifest['policy_config'] == saved['config']
    assert manifest['start_step'] < saved['step'] <= manifest['steps_requested']
    history = [json.loads(line) for line in (checkpoint.parent/'history.jsonl').read_text().splitlines()]
    assert any(row['step'] == saved['step'] for row in history)
    for value in saved['state_dict'].values():
        assert not value.is_floating_point() or torch.isfinite(value).all()
    for field, value in [('behavior_anchor_checkpoint_sha256', anchor['checkpoint_sha256']),
                         ('behavior_archive_sha256', anchor['data_sha256'])]:
        if field in saved:
            assert saved[field] == value
        saved[field] = value
    saved['anchor_lineage_migration'] = {'source': str(checkpoint), 'sha256': sha256(checkpoint),
        'manifest': str(manifest_path), 'manifest_sha256': sha256(manifest_path)}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, output)
    report = {**saved['anchor_lineage_migration'], 'output': str(output), 'output_sha256': sha256(output),
        'step': saved['step'], 'scope': 'Metadata-only anchor-lineage migration; actor/optimizer/RNG values preserved.'}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();print(json.dumps(migrate(a.checkpoint,a.output)))
