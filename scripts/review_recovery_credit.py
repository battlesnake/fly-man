"""Run the declared frozen audit and inspect its saved diagnostic outputs."""
import json
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyze-existing',action='store_true')
    args=parser.parse_args()
    module='scripts.recover_credit_report' if args.analyze_existing else 'scripts.audit_recovery_credit'
    subprocess.run([sys.executable,'-u','-B','-m',module],check=True)
    root=Path('artifacts/verification/recovery-credit-20261103')
    report=json.loads((root/'report.json').read_text())
    assert report['completed'] and report['actor_and_critic_unchanged']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for label,color in (('recovery-prefix','#7b52a1'),('nominal','#23886a')):
        rows=report['groups'][label]
        for ax,key in zip(axes,('mean_value_minus_sample','mean_gae_target_minus_sample')):
            ax.plot([r['lower_seconds'] for r in rows],[r[key] for r in rows],'o-',label=label,color=color)
            ax.axhline(0,color='gray',lw=.6)
    for ax,title in zip(axes,('Value minus realized terminal return','GAE target minus realized terminal return')):
        ax.set_title(title);ax.set_xlabel('Time before termination: bucket lower edge (s)')
        ax.set_ylabel('Mean difference, scaled reward units');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Frozen stochastic rollouts · observed terminals only · sample noise and selection remain')
    fig.tight_layout();fig.savefig(root/'credit-diagnostic.png',dpi=150);fig.savefig(root/'credit-diagnostic.svg');plt.close(fig)
    viewer=Path('artifacts/three-viewer-prefix-stability-20261103')
    shutil.copy2(viewer/'browser-check.json',viewer/'browser-check-before-invalid-preview.json')
    with (root/'invalid-viewer.log').open('x') as log:
        subprocess.run(['node','scripts/check_fullbody_viewer.mjs',str(viewer)],stdout=log,stderr=subprocess.STDOUT,check=True)
    browser=json.loads((viewer/'browser-check.json').read_text())
    assert browser['passed'] and browser['capturedInvalid']
    (root/'review-complete.json').write_text(json.dumps({'completed':True,'diagnostic':str(root/'report.json'),
        'plot':str(root/'credit-diagnostic.png'),'invalid_preview':str(viewer/'preview-invalid.png'),
        'scope':'Frozen numerical diagnostic and browser-verified selected endpoint replays; no training, qualification or promotion.'},indent=2)+'\n')


if __name__=='__main__':main()
