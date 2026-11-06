"""Completed-endpoint admission and immutable native evaluation shard handling."""
import hashlib
import json
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8*1024*1024):
            value.update(chunk)
    return value.hexdigest()


def completed_endpoint(training, campaign):
    training, campaign = Path(training), Path(campaign)
    result = json.loads((training/'result.json').read_text())
    spec = json.loads(campaign.read_text())
    if (training/'failure.json').exists() or not result['complete']:
        raise ValueError('Only a complete, nonfailed fixed endpoint can receive physical review')
    run = spec['runs'][result['run']]
    if result['updates'] != run['target_updates'] or result['target_updates'] != run['target_updates']:
        raise ValueError('Wrong fixed optimizer endpoint')
    if result['spec_sha256'] != digest(campaign):
        raise ValueError('Changed campaign')
    checkpoint = training/'checkpoint.pt'
    if digest(checkpoint) != result['checkpoint_sha256']:
        raise ValueError('Changed completed checkpoint')
    return spec, result, checkpoint


def completed_case(folder, expected_case, identity):
    folder = Path(folder)
    report = json.loads((folder/'metrics.json').read_text())
    if not report['completed'] or report['engineering'] or report['case'] != expected_case:
        raise ValueError('Incomplete or different physical case')
    if json.loads((folder/'identity.json').read_text()) != identity:
        raise ValueError('Physical case belongs to a different controller or recorder')
    for name, expected in report['files'].items():
        if digest(folder/name) != expected:
            raise ValueError(f'Changed physical evidence: {folder/name}')
    return report
