"""Plot already saved held-out diagnostic predictions; no model or physics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('artifacts/verification/foot-features-20261104-v3')
    report=json.loads((root/'report.json').read_text());assert report['completed']
    rows=[r for r in report['recordings'] if r['split']=='held-out-training-start']
    assert len(rows)==4
    fig,axes=plt.subplots(4,4,figsize=(16,11),layout='constrained')
    with np.load(root/'diagnostic-predictions.npz') as arrays:
        for i,row in enumerate(rows):
            label=row['label'];t=arrays[label+'_time']
            actual=arrays[label+'_actual'];prediction=arrays[label+'_prediction']
            for j,column in enumerate((0,4,3,7)):
                scale=100 if column in (0,4) else 1
                ax=axes[i,j]
                ax.plot(t,actual[:,column]*scale,label='Measured',lw=1.1)
                ax.plot(t,prediction[:,column]*scale,label='Linear prediction',lw=.9,alpha=.8)
                ax.set_title(f"{row['label']} · {report['labels'][column]}",fontsize=9)
                ax.set_xlabel('Time (s)');ax.set_ylabel('cm' if scale==100 else 'm/s')
                ax.grid(alpha=.2)
                if i==0 and j==0:ax.legend(fontsize=8)
    fig.suptitle('Foot feedback on held-out training start 762\nAll four saved branches; valid pre-fall windows only. Diagnostic predictions, not a controller.')
    for extension in ('png','svg'):
        path=root/('held-out-foot-traces.'+extension);assert not path.exists();fig.savefig(path,dpi=130)
    plt.close(fig)
    print(json.dumps({'completed':True,'plots':4,'new_physics':0,'new_fit':False}))


if __name__=='__main__':main()
