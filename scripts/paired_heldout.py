"""Paired comparison of two eval_student runs on development cases NOT used for
model selection (pair % 10 >= 2; the n20 selection subset is pair % 10 < 2)."""
import json
import sys
from pathlib import Path

base, new = Path(sys.argv[1]), Path(sys.argv[2])
cases = {c['id']: c for c in json.loads(Path('artifacts/verification/common-native-review-20261106/cases.json').read_text())['cases']}
out = {}
for subset, keep in (('heldout', lambda p: p % 10 >= 2), ('selection', lambda p: p % 10 < 2)):
    rows = {}
    for d in sorted((new/'cases').iterdir()):
        c = cases[d.name]
        if not keep(c['pair']) or not (base/'cases'/d.name/'metrics.json').exists():
            continue
        a = json.loads((base/'cases'/d.name/'metrics.json').read_text())['outcome']
        b = json.loads((d/'metrics.json').read_text())['outcome']
        r = rows.setdefault(c['condition'], dict(n=0, base=0, new=0, gained=0, lost=0, base_t=0., new_t=0.))
        sa, sb = not a['event'], not b['event']
        r['n'] += 1; r['base'] += sa; r['new'] += sb; r['gained'] += sb and not sa; r['lost'] += sa and not sb
        r['base_t'] += a['time']; r['new_t'] += b['time']
    for r in rows.values():
        r['base_t'] = round(r['base_t']/r['n'], 1); r['new_t'] = round(r['new_t']/r['n'], 1)
    out[subset] = rows
print(json.dumps(out, indent=1))
