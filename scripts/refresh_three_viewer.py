"""Update the viewer interface while retaining the verified recorded motion payload."""
from datetime import datetime
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=root/'artifacts/three-viewer')
output=parser.parse_args().output.resolve()
subprocess.run(['npm','run','build'],cwd=root/'web/viewer',check=True)
page=(output/'index.html').read_text()
start=page.index('<script id="run-data" type="application/json">')+len('<script id="run-data" type="application/json">')
end=page.index('</script>',start)
payload=page[start:end]
payload_digest=hashlib.sha256(payload.encode()).hexdigest()
bundle=(root/'web/viewer/dist/viewer.js').read_text().replace('</script','<\\/script')
template=(root/'web/viewer/index.html').read_text()
report=json.loads((output/'manifest.json').read_text())
if report.get('body_variant')=='full':
    template=template.replace('../review/index.html','../fullbody-review/index.html')
elif '../balance-review/index.html' in page:
    template=template.replace('../review/index.html','../balance-review/index.html')
(output/'index.html').write_text(template.replace('__RUN_DATA__',payload).replace('__VIEWER_BUNDLE__',bundle))
if not (output/'manifest-export.json').exists():
    shutil.copy2(output/'manifest.json',output/'manifest-export.json')
sources=[root/f'web/viewer/{name}' for name in ('index.html','viewer.js','package.json','package-lock.json')]
sources += [Path(__file__),root/('scripts/check_fullbody_viewer.mjs' if report.get('body_variant')=='full' else 'scripts/check_three_viewer.mjs')]
for source in sources:
    target=output/'source_snapshot'/source.relative_to(root)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target)
report['ui_updated_at']=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat()
report['ui_source_hashes']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
updated=(output/'index.html').read_text()
updated_start=updated.index('<script id="run-data" type="application/json">')+len('<script id="run-data" type="application/json">')
updated_end=updated.index('</script>',updated_start)
assert hashlib.sha256(updated[updated_start:updated_end].encode()).hexdigest()==payload_digest
report['motion_payload_sha256']=payload_digest
report['ui_refresh_preserved_motion_payload']=True
report['html_bytes']=(output/'index.html').stat().st_size
(output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('ui_updated_at','html_bytes','motion_payload_sha256')}))
