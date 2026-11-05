"""Inspect the completed reference-timing diagnostic without rerunning physics."""
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    source=Path('artifacts/biomechanics/reference-timing-v2-20261102')
    report=json.loads((source/'report.json').read_text())
    assert report['passed_engineering_checks'] and len(report['runs'])==20
    assert report['rate_one_native_identity_exact'] and report['all_common_prefixes_through_1p4_exact']
    review=Path('artifacts/timing-review-20261102');review.mkdir(parents=True,exist_ok=False)
    viewer=Path('artifacts/three-viewer-timing-20261102')
    wanted=[(f'rate-{rate:g}',scenario,seed) for scenario,seed,rates in
        [('calm',781,[1.,1.25]),('back-sustained-10Ns',780,[1.,.75,1.25]),('right-jab-10Ns',780,[1.,.75,1.25])]
        for rate in rates]
    selected=[]
    for key in wanted:
        row=next(r for r in report['runs'] if (r['branch'],r['scenario'],r['seed'])==key)
        assert row['invalid'] is None
        if row['fall']:assert row['seconds']-row['fall']['time']>=1.5-1e-9
        selected.append({'path':row['path'],'label':f'{row["branch"]} · {row["scenario"]} · {row["seed"]}',
            'group':'Scripted reference-timing diagnostic',
            'reason':'Retained fly weights; reference conditioning rate changes only from 1.4 to 1.8 s, leaving a phase offset afterward. '
                'Physical time and applied pushes are unchanged. The optional ghost shows the original fixed-clock reference. '
                'All twelve pushed trials fell; this is not learned recovery. '
                +(f'Fall at {row["fall"]["time"]:.2f} s, with complete aftermath.' if row['fall'] else f'No fall through {row["seconds"]:.2f} s.')})
    def link(path):return html.escape(os.path.relpath(path,review),quote=True)
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in
        (row['branch'],row['scenario'],row['seed'],f'Fall {row["fall"]["time"]:.2f} s' if row['fall'] else f'No fall {row["seconds"]:.2f} s',row['recovery']))+'</tr>'
        for row in report['runs'])
    contacts=source/'contacts'
    plot=contacts/'rate-1.25-back-sustained-10Ns-780.png'
    # Contact plot filenames belong to the analysis tool; link only existing artifacts.
    related=sorted(contacts.glob('rate-1.25-back-sustained-10Ns-780*'))
    links=' · '.join(f'<a href="{link(p)}">{html.escape(p.name)}</a>' for p in related)
    (review/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Fly — reference timing</title><style>body{font:16px/1.6 system-ui;background:#10191f;color:#e0edf4;max-width:1100px;margin:3rem auto;padding:0 1rem}a{color:#74ddce}table{border-collapse:collapse}th,td{text-align:left;padding:.5rem;border-bottom:1px solid #354650}</style><h1>Reference timing alone did not rescue these walks</h1>'''
        +f'<p><a href="{link(viewer/"index.html")}">Open eight matched replays</a> · <a href="{link(source/"report.json")}">Complete diagnostic report</a></p>'
        +'<p>The same fly controller receives temporarily slower or faster reference conditioning. Physical time, forces and body dynamics are unchanged. This is a scripted diagnostic, not a learned rhythm controller. Rate one matches the unmodified controller exactly.</p>'
        +'<p>All twelve pushed cases fell. Faster conditioning delayed one back-shove fall from 3.14 to 4.34 seconds, but caused a previously surviving calm start to fall at 7.82 seconds. Earlier qualified landings appear in some traces; they did not establish regained balance or an extra recovery step. Selected falls include at least 1.5 seconds of aftermath.</p>'
        +'<p>The optional reference ghost retains the original fixed clock. The actual changed conditioning targets and times are stored separately in each recording.</p>'
        +'<table><tr><th>Rate</th><th>Condition</th><th>Start</th><th>Outcome</th><th>Recovery diagnostic</th></tr>'+table+'</table><p>'+links+'</p></html>')
    config=review/'selected-runs.json';config.write_text(json.dumps(selected,indent=2)+'\n')
    subprocess.run(['npm','run','build','--prefix','web/viewer'],check=True)
    subprocess.run([sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(config),'--output',str(viewer),
        '--body','full','--hide-tendons','--review',str(review/'index.html')],check=True)
    subprocess.run(['node','scripts/check_fullbody_viewer.mjs',str(viewer)],check=True)
    shutil.copy2(__file__,review/Path(__file__).name)
    (review/'report.json').write_text(json.dumps({'passed':True,'runs':len(selected),'viewer':str(viewer),
        'scope':'Existing diagnostic recordings only; no new dynamics or learned recovery.'},indent=2)+'\n')


if __name__=='__main__':main()
