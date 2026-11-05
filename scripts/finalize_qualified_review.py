"""Verify the retained initializer and connect the already-validated local review pages."""
from datetime import datetime
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import sys

from human_fly.runtime import ZONE


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


anchor=Path('artifacts/fullbody/qualified-behavior-20261031/anchor-check.json')
if not anchor.exists():
    subprocess.run([sys.executable,'-B','-m','scripts.check_retained_initializer'],check=True)
assert json.loads(anchor.read_text())['passed']
viewer=Path('artifacts/three-viewer-qualified-20261031')
review=Path('artifacts/qualified-review-20261031')
assert json.loads((viewer/'browser-check.json').read_text())['passed']
assert json.loads((review/'browser-check.json').read_text())['passed']
page=viewer/'index.html';before=digest(page);text=page.read_text()
old='<a href="../fullbody-review/index.html">Videos &amp; all results</a>'
new='<a href="../qualified-review-20261031/index.html">Videos &amp; all results</a>'
if old in text:
    assert text.count(old)==1
    changed=text.replace(old,new,1)
    # Only this header link changes; preserve the complete embedded run payload.
    assert text[text.index('<script'):]==changed[changed.index('<script'):]
    temporary=page.with_suffix('.html.partial');temporary.write_text(changed);temporary.replace(page)
else:
    assert text.count(new)==1
del text


class Links(HTMLParser):
    def __init__(self): super().__init__();self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a': self.hrefs.extend(value for key,value in attrs if key=='href')


parser=Links();parser.feed(page.read_text())
assert '../qualified-review-20261031/index.html' in parser.hrefs
parser=Links();parser.feed((review/'index.html').read_text())
assert '../three-viewer-qualified-20261031/index.html' in parser.hrefs
for href in parser.hrefs: assert (review/href).resolve().is_file(),href
source=viewer/'source_snapshot/scripts/finalize_qualified_review.py';source.parent.mkdir(exist_ok=True)
shutil.copy2(__file__,source)
manifest=json.loads((viewer/'manifest.json').read_text())
manifest.update(html_bytes=page.stat().st_size,review_page=str(review/'index.html'),
    navigation_postprocessing={'created_at':datetime.now(ZONE).isoformat(),
        'source_sha256':digest(Path(__file__)),'html_before_sha256':before,
        'html_after_sha256':digest(page),'embedded_run_payload_unchanged':True,
        'reciprocal_local_links_checked':True})
(viewer/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
result={'passed':True,'anchor_check':str(anchor),'viewer':str(page),'videos':str(review/'index.html'),
    'reciprocal_local_links_checked':True,'embedded_run_payload_unchanged':True}
(review/'final-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
