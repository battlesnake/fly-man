"""Strict provenance for the separately authorized interrupted-job continuation."""
import json
from pathlib import Path

import torch

from human_fly.intrinsic_graph_fit import ROOT, VERSION, TARGET
from human_fly.stage0 import sha256
from scripts.train_intrinsic_graph_fit import qualification

AUDIT=Path('artifacts/verification/intrinsic-interruption-20261105')


def audit_receipt():
    report=json.loads((AUDIT/'report.json').read_text())
    assert report['passed'] and report['qualification_sha256']==qualification()
    for p,h in report['source_sha256'].items():assert sha256(Path(p))==h,p
    for p,h in report['interrupted_artifact_sha256'].items():assert sha256(Path(p))==h,p
    assert not (ROOT/'training/failure.json').exists()
    assert not (ROOT/'training/result.json').exists()
    return sha256(AUDIT/'report.json')


def verify_runtime_result(result,segment):
    audit_sha=audit_receipt()
    assert result['continuation_audit_sha256']==audit_sha
    p=Path(result['runtime_record']);assert p.parent==Path('artifacts/runtime')
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    cmd=rows[0]['command'];assert rows[0]['event']=='start' and not rows[0]['gpu']
    assert cmd[cmd.index('-m')+1]=='scripts.continue_intrinsic_fit'
    assert Path(cmd[cmd.index('--output')+1])==segment
    assert Path(cmd[cmd.index('--resume')+1])==Path(result['resumed_from'])
    assert sha256(Path(result['resumed_from']))==result['resumed_sha256']
    assert rows[-1]['event']=='finish' and rows[-1]['reason']=='completed' and rows[-1]['returncode']==0


def load_resume(path,qualified,audit_sha,engineering=False):
    report=json.loads((AUDIT/'report.json').read_text())
    assert path.parent.parent==ROOT and not (path.parent/'failure.json').exists()
    if path==Path(report['checkpoint']):
        assert sha256(path)==report['checkpoint_sha256']
        if not engineering:
            assert not any('-check' not in p.name for p in ROOT.glob('training-recovered-*')), 'Continuation already exists'
    else:
        assert path.parent.name.startswith('training-recovered-')
        if not engineering:assert '-check' not in path.parent.name,'Engineering checkpoint excluded'
        result=json.loads((path.parent/'result.json').read_text())
        assert not result['completed_endpoint'] and result['stop_reason']=='deadline'
        verify_runtime_result(result,path.parent)
        assert result['checkpoint_sha256']==sha256(path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['production'] and saved['qualification_sha256']==qualified
    assert saved['algorithm']==VERSION and saved['target_updates']==TARGET
    assert report['supervised_updates']<=saved['supervised_updates']<TARGET
    if path!=Path(report['checkpoint']):assert saved['continuation_audit_sha256']==audit_sha
    return saved
