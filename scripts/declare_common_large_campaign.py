"""Seal nine fresh 1.6M-dose fits only after the balanced pack is complete."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from human_fly.common_review_batch import digest
from scripts.run_common_student_batch import next_segment

ROOT = Path('artifacts/repertoire/common-students-20261106')
EXTRA_SOURCES = ('scripts/common_campaign_entry.py', __file__,
                 'human_fly/common_data_packing.py', 'scripts/pack_common_student_large.py',
                 'tests/test_common_campaign_entry.py', 'ops/common-large-student-campaign-20261106.md')


def main():
    original = ROOT / 'campaign.json'
    old = json.loads(original.read_text())
    for path, expected in old['source_sha256'].items():
        assert digest(path) == expected, path
    checked = json.loads((ROOT / 'all-endpoints-verified.json').read_text())
    # Original endpoint completeness is checked from each immutable result;
    # this does not repeat its physical review or optimizer qualification.
    assert checked['completed'] and len(checked['endpoints']) == 18
    for run in old['order']:
        selection = next_segment(ROOT, run, digest(original), old['runs'][run]['target_updates'])
        assert selection['complete']
        path = Path(selection['training']) / 'result.json'
        result = json.loads(path.read_text())
        assert result['complete'] and result['updates'] == old['runs'][run]['target_updates']
        assert result['spec_sha256'] == digest(original)
    pack = ROOT / 'data/rows-1600000'
    data_path = pack / 'report.json'
    data = json.loads(data_path.read_text())
    assert data['completed'] and data['rows'] == 1_600_000 and data['episodes'] == 6400
    assert data['per_stratum'] == 1600 and data['new_physical_decisions'] == 0
    assert data['normalization_sha256'] == digest(ROOT / 'prepared/normalization.npz')
    for name, expected in data['files'].items():
        assert digest(pack / name) == expected, name
    for path, expected in data['source_sha256'].items():
        assert digest(path) == expected, path
    qualification = json.loads(Path(old['qualification']).read_text())
    assert digest(old['qualification']) == old['qualification_sha256']
    assert qualification['passed'] and qualification['normalization_sha256'] == data['normalization_sha256']
    routing = Path('artifacts/verification/common-campaign-routing-20261106/report.json')
    report = json.loads(routing.read_text())
    assert report['passed'] and report['new_physical_decisions'] == report['optimizer_updates'] == 0
    for path, expected in report['source_sha256'].items():
        assert digest(path) == expected, path
    runs, order = {}, []
    for seed in (61106111, 61106112, 61106113):
        for kind in ('graph', 'mlp', 'gru'):
            name = f'{kind}-1600000-{seed}'
            order.append(name)
            runs[name] = dict(kind=kind, seed=seed, target_updates=16384,
                              data=str(pack), data_report_sha256=digest(data_path))
    source = dict(old['source_sha256'])
    source.update({p: digest(p) for p in EXTRA_SOURCES})
    spec = dict(version=old['version'], declared_before_training=True,
                created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
                extension_of=str(original), extension_of_sha256=digest(original),
                qualification=old['qualification'], qualification_sha256=old['qualification_sha256'],
                routing_qualification=str(routing), routing_qualification_sha256=digest(routing),
                source_sha256=source, pause_marker_sha256=old['pause_marker_sha256'],
                runs=runs, order=order, physical_plan=old['physical_plan'],
                notes='Separate 1.6M expert-state dose; same fresh initialization, normalization, '
                      '16384 updates and target exposure. Not convergence, DAgger or model promotion.')
    output = ROOT / 'large-dose'
    output.mkdir(exist_ok=False)
    (output / 'campaign.json').write_text(json.dumps(spec, indent=2) + '\n')
    print(json.dumps(dict(campaign=str(output / 'campaign.json'), sha256=digest(output / 'campaign.json'),
                         runs=9, new_physical_decisions=0, optimizer_updates=0)), flush=True)


if __name__ == '__main__':
    main()
