"""Readable saved-command plot only; preserve the original gallery and figure."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('viewer',type=Path);args=parser.parse_args()
    output=args.viewer/'commands-readable.png';receipt=args.viewer/'commands-readable.json'
    if output.exists() or receipt.exists():raise ValueError('Preserve existing presentation output')
    source=args.viewer/'index.html';before=digest(source)
    payload=json.loads(re.search(r'<script id="motion-data" type="application/json">(.*?)</script>',source.read_text(),re.S).group(1))
    assert payload['mobilityCommands'] and 0<len(payload['clips'])<=30
    clips=payload['clips'];fig,axes=plt.subplots(len(clips),2,figsize=(13,3.6*len(clips)),squeeze=False,layout='constrained')
    for clip,pair in zip(clips,axes):
        t=np.asarray(clip['time']);v=np.asarray(clip['mechanics']['velocity']);goals=np.asarray([[np.nan]*3 if g is None else g for g in clip['executedCommands']])
        for axis,coordinate in zip(pair,range(2)):
            axis.plot(t,v[:,coordinate],label='Actual COM velocity',marker='o' if len(t)==1 else None)
            if len(t)>1:axis.step(t,goals[:,coordinate],where='pre',label='Executed interval command' if 'COUNTERFACTUAL' not in clip['commandEvidence'] else 'Counterfactual zero overlay')
            else:axis.text(.5,.1,'No executed command or interval',transform=axis.transAxes,ha='center',fontsize=9)
            if clip['fallTime'] is not None:
                axis.axvline(clip['fallTime'],color='grey',ls='--',label='Fall')
                axis.axvspan(clip['fallTime'],t[-1],color='grey',alpha=.1)
            title=f"{clip['caseId']} · {'xy'[coordinate]}\n"+textwrap.fill(clip['commandEvidence'],46)
            axis.set(title=title,xlabel='Recorded seconds',ylabel='m/s');axis.grid(alpha=.2);axis.legend(fontsize=8)
    fig.suptitle('Saved engineering displays only · shaded fall tails are not success evidence',fontsize=12)
    fig.savefig(output,dpi=140);plt.close(fig);assert digest(source)==before
    receipt.write_text(json.dumps(dict(passed=True,source_sha256={__file__:digest(__file__)},input_sha256=before,
        output_sha256=digest(output),original_plot_sha256=digest(args.viewer/'commands.png'),
        change='Wrapped titles, visible point for initial-only state; same saved values. Original plot and gallery unchanged.',
        physical_decisions=0,inferences=0,optimizer_updates=0),indent=2)+'\n')


if __name__=='__main__':main()
