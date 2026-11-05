"""Check extracted screen calculations against all three measured pilot reports."""
import json
from pathlib import Path
from human_fly.development_screen import screen

baseline=Path('artifacts/fullbody/curriculum-preparation-20261031/calibration')
root=Path('artifacts/recovery/behavior-comparison-20261031')
for name in ('full','readout','preserved-readout'):
    expected=json.loads((root/name/'report.json').read_text())
    actual=screen(root/name/'development',baseline)
    for key,value in actual.items(): assert value==expected[key],(name,key)
print('Three recorded development reports reproduce exactly with the shared gate calculations.')
