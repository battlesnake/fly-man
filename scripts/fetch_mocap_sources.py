"""Fetch a bounded public mocap seed collection, retaining source terms and hashes."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path('/home/mark/tmp/human-fly/mocap-20261104')
MANIFEST = Path('artifacts/mocap/source-manifest-20261104.json')


def fetch(url, path, limit):
    if path.exists():
        data = path.read_bytes()
    else:
        req = urllib.request.Request(url, headers={'User-Agent': 'HumanFly research mocap preparation'})
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError('Download exceeds declared bound')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as output:
            output.write(data)
    return {'url': url, 'path': str(path), 'bytes': len(data), 'sha256': sha256(data).hexdigest()}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    records = []
    assets = [
        ('https://accad.osu.edu/research/motion-lab/mocap-system-and-data', 'accad-source.html', 2_000_000),
        ('http://mocap.cs.cmu.edu/', 'cmu-source.html', 2_000_000),
        ('http://mocap.cs.cmu.edu/faqs.php', 'cmu-faq.html', 2_000_000),
        ('https://www.ianxmason.com/100style/', '100style-source.html', 2_000_000),
    ]
    assets += [('https://accad.osu.edu/sites/accad.osu.edu/files/' + name + '_bvh.zip', name + '_bvh.zip', 20_000_000)
               for name in ('Male2', 'Male1', 'Female1')]
    assets += [('http://mocap.cs.cmu.edu/search.php?subjectnumber=' + subject, 'cmu-subject-' + subject + '.html', 2_000_000)
               for subject in ('05', '06', '12', '13', '02', '14')]
    conversion = 'https://raw.githubusercontent.com/Shriinivas/cmubvh/3bc9c75c481ac6e622f3c378369b293d8de9be45/'
    assets.append((conversion + 'READMEFIRST.txt', 'cmu-conversion-readme.txt', 100_000))
    for folder, clip in [('Sequence-001-009', '05_11'), ('Sequence-001-009', '05_12'),
                         ('Sequence-001-009', '06_01'), ('Sequence-010-014', '12_01')]:
        assets.append((conversion + folder + '/' + clip[:2] + '/Data/' + clip + '.zip', 'cmu-' + clip + '.zip', 5_000_000))
    result = {'created_at': datetime.now().astimezone().isoformat(), 'records': records,
              'fetch_source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_terms': {'accad': 'CC BY 3.0, source page retained', 'cmu': 'Read saved official terms before selecting clips',
                               '100style': 'CC BY 4.0, source page retained; motion not yet downloaded'},
              'scope': 'Source assets only; no retargeting or learned movement result.'}
    try:
        for url, name, limit in assets:
            record = fetch(url, ROOT / name, limit)
            records.append(record)
            if name.endswith('.zip'):
                with zipfile.ZipFile(record['path']) as archive:
                    members = [i for i in archive.infolist() if i.filename.lower().endswith('.bvh')]
                    assert sum(i.file_size for i in members) < 200_000_000
                    record['bvh_files'] = []
                    for info in members:
                        # Flatten names and reject collisions instead of trusting archive paths.
                        path = ROOT / name.removesuffix('.zip') / Path(info.filename).name
                        data = archive.read(info)
                        if path.exists():
                            assert path.read_bytes() == data
                        else:
                            path.parent.mkdir(exist_ok=True)
                            with path.open('xb') as output:
                                output.write(data)
                        record['bvh_files'].append({'name': info.filename, 'path': str(path), 'bytes': len(data), 'sha256': sha256(data).hexdigest()})
            MANIFEST.write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({k: v for k, v in record.items() if k != 'bvh_files'}), flush=True)
        result['complete'] = True
    except BaseException as exc:
        result['complete'] = False
        result['error'] = repr(exc)
        raise
    finally:
        MANIFEST.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
