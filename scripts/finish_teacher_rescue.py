"""Finish saved regional diagnostics with one scientific worker at a time."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/fullbody/teacher-rescue-20261031')
rows=json.loads((root/'regional/comparisons.json').read_text())
assert len(rows)==6
for region in ('legs','upper','arms'):
    for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
        subprocess.run([sys.executable,'-B','-m',module,str(root/'regional'/region)],check=True)
subprocess.run([sys.executable,'-u','-B','-m','scripts.build_rescue_viewer'],check=True)
