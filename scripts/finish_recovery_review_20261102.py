"""Repair missing export metadata without changing any recorded physics."""
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256, source_manifest
from scripts.probe_correction_mechanics import branch_manifests

root = Path('artifacts/biomechanics/correction-mechanics-20261102')
source = Path('artifacts/fullbody/early-correction-20261102')
manifest = json.loads((source/'manifest.json').read_text())
assert source_manifest('full')['files'] == manifest['files']
assert sha256(Path(manifest['checkpoint'])) == manifest['checkpoint_sha256']
controls = json.loads((root/'controls.json').read_text())
for row in controls:
    for kind in ('calm', 'pushed'):
        assert sha256(Path(row[kind])/'traces.npz') == row[kind+'_trace_sha256']
    metrics = json.loads((Path(row['calm'])/'metrics.json').read_text())
    assert metrics['seed'] == row['seed']
    assert metrics['correction']['scheduled_takeover_seconds'] == manifest['branches'][row['branch']]
branch_manifests(root, source, manifest)
(root/'manifest-repair.json').write_text(json.dumps({
    'reason': 'Missing episode-parent manifests prevented viewer export.',
    'source_manifest_sha256': sha256(source/'manifest.json'),
    'recorded_trace_hashes_reverified': len(controls)*2,
    'recordings_changed': False,
    'provenance': 'Original source metadata plus the recorded calm-control schedule. See original probe snapshot and controls.json.'}, indent=2)+'\n')

output = 'artifacts/three-viewer-recovery-v2-20261102'
review = Path('artifacts/recovery-review-20261102/index.html')
# The failed first export wrote no files; preserve its directory and console log.
review.write_text(review.read_text().replace('three-viewer-recovery-20261102', 'three-viewer-recovery-v2-20261102'))
subprocess.run([sys.executable, '-u', '-B', '-m', 'human_fly.three_export',
    '--runs', str(review.parent/'selected-runs.json'), '--body', 'full',
    '--hide-tendons', '--output', output, '--review', str(review)], check=True)
subprocess.run(['node', 'scripts/check_fullbody_viewer.mjs', output], check=True)
print(json.dumps({'review': str(review), 'viewer': output, 'recordings_changed': False}), flush=True)
