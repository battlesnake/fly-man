"""Preserve a failed GPU engineering run; repair saved metadata without inference."""
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from human_fly.sequence_bank import digest,write_json

ORIGINAL=Path('artifacts/verification/task-sac-cuda-20261107')
ROOT=ORIGINAL/'failure-audit'
RUNTIME=Path('artifacts/runtime/20261107T005828-2616641.jsonl')
SCOPE=Path('artifacts/runtime/task-sac-cuda-20261107-scope.json')
CONSOLE=Path('artifacts/runtime/task-sac-cuda-20261107-console.log')


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    result=dict(completed=False,model_inferences=0,optimizer_updates=0,physical_decisions=0,gpu_operations=0)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        torch.set_num_threads(1)
        original=json.loads((ORIGINAL/'report.json').read_text())
        scope=json.loads(SCOPE.read_text())
        runtime=[json.loads(x) for x in RUNTIME.read_text().splitlines()]
        assert not original['passed'] and original['actual_updates']==12 and original['differences']==[]
        assert scope['exit']==1 and scope['terminated_by']=='normal'
        assert runtime[-1]['event']=='finish' and runtime[-1]['returncode']==1 and runtime[-1]['reason']=='completed'
        assert 'TorchVersion' in original['error'] and 'native=torch.load' in CONSOLE.read_text()
        preserved=[p for p in ORIGINAL.iterdir() if p.is_file()]+[RUNTIME,SCOPE,CONSOLE]
        result['original_sha256']={str(p):digest(p) for p in preserved}
        for p,h in original['source_sha256'].items():assert digest(p)==h,p
        result['original_source_sha256']=original['source_sha256']
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            output=torch.load(ORIGINAL/'cpu-actions.pt',map_location='cpu',weights_only=True)
        assert output['actions'].shape==(4,700) and torch.isfinite(output['actions']).all() and output['cuda'] is None
        repaired=dict(actions=output['actions'],torch=str(output['torch']),cuda=None)
        torch.save(repaired,ROOT/'cpu-actions-safe.pt')
        reread=torch.load(ROOT/'cpu-actions-safe.pt',map_location='cpu',weights_only=True)
        torch.testing.assert_close(reread['actions'],output['actions'],rtol=0,atol=0)
        events=json.loads((ORIGINAL/'pacing-events.json').read_text())
        phases=[x for x in events['blocks'] if x['phase'].startswith('update-')]
        assert len(phases)==60
        durations=np.array([x['work_seconds'] for x in phases]).reshape(12,5)
        pauses=[x['seconds'] for x in events['events'] if x['event']=='pause']
        result.update(metadata_repair_exact=True,repaired_cpu_result_sha256=digest(ROOT/'cpu-actions-safe.pt'),
            original_scope_failed=True,original_numerical_report_still_failed=True,exact_restore_completed_before_loader_error=True,
            native_action_parity_complete=False,pacing_admitted=False,update_phase_ms=(durations*1000).tolist(),
            maximum_update_phase_seconds=float(durations.max()),maximum_after_first_update_seconds=float(durations[1:].max()),
            original_initialization_max_seconds=max(x['work_seconds'] for x in events['blocks'] if x['phase']=='setup'),
            original_pause_count=len(pauses),minimum_pause_seconds=min(pauses),
            original_peak_vram_bytes=runtime[-1]['peak_vram_bytes'],original_scope_seconds=scope['wall_us']/1e6,
            original_peak_rss_bytes=scope['peak_rss_bytes'],cause_of_cold_delay='Unestablished; host/block timing is not kernel-active time')
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for i,label in enumerate(('Target/critic forward','Critic backward/Adam','Actor forward','Actor backward/Adam','Temperature/target checks')):
            ax.plot(np.arange(1,13),durations[:,i]*1000,marker='o',label=label)
        ax.axhline(20,color='red',linestyle='--',label='Declared admission bound')
        ax.axvline(8.5,color='gray',linestyle=':',label='Disk restore; updates5–8 repeated')
        ax.set(title='Failed pacing admission: retain cold and restored timings',xlabel='Actual engineering update attempt',ylabel='Synchronized phase wall time (ms)')
        ax.legend(fontsize=8);ax.grid(alpha=.25);fig.savefig(ROOT/'phase-wall-times.png',dpi=160);plt.close(fig)
        for p,h in result['original_sha256'].items():assert digest(p)==h,p
        result.update(completed=True,plot_sha256=digest(ROOT/'phase-wall-times.png'),
            source_sha256={p:digest(p) for p in ('scripts/audit_task_sac_cuda_failure.py','ops/task-sac-cuda-failure-20261107.md')})
    except BaseException as exc:
        result['error']=repr(exc);write_json(ROOT/'failure.json',dict(error=repr(exc)))
        raise
    finally:
        result['elapsed_seconds']=time.monotonic()-started;write_json(ROOT/'report.json',result)
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
