"""Plot the completed teaching fit; loss is not a recovery metric."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path(sys.argv[1]);rows={}
    for path in sorted(root.glob('training*/history.jsonl')):
        for line in path.read_text().splitlines():
            r=json.loads(line);rows[r['step']]=r
    history=[rows[k] for k in sorted(rows)];assert history[-1]['step']==4096
    steps=[r['step'] for r in history];fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for family in ('intervention','coast','calm','prior'):
        axes[0].plot(steps,[r['errors'][family]['command_mse'] for r in history],label=family)
        axes[1].plot(steps,[r['errors'][family]['max_state_rms'] for r in history],label=family)
    axes[0].set_ylabel('Mean command squared error');axes[0].legend()
    axes[1].set_ylabel('Largest per-state command RMS error')
    axes[2].plot(steps,[r['adaptive_weight_norm'] for r in history]);axes[2].set_ylabel('Adaptive readout weight norm')
    for ax in axes:ax.set_xlabel('Fit updates');ax.grid(alpha=.2)
    fig.suptitle('Qualified offline teaching examples · fitting diagnostics\nPhysical walking and recovery are evaluated separately')
    for suffix in ('png','svg'):fig.savefig(root/('teaching-fit.'+suffix),dpi=150)
    plt.close(fig)


if __name__=='__main__':main()
