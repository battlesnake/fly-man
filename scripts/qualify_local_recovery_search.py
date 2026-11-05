"""Native reset/replay and bounded teaching-intervention qualification."""
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from scripts.local_recovery_search import SearchBatch,inputs
from human_fly.stage0 import sha256
from human_fly.runtime import seconds_available,ZONE


def main():
    assert torch.version.cuda is None and not torch.cuda.is_available(),'CPU-only qualification required'
    assert seconds_available(datetime.now(ZONE),600.)>=590.,'Insufficient overnight shutdown margin'
    root=Path('artifacts/verification/local-recovery-search-20261103');root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.set_num_threads(2)
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_local_plan.py','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    student,basis,pin=inputs();before={k:v.clone() for k,v in student.policy.state_dict().items()}
    batch=SearchBatch(student,basis,root/'faults');reports=[];count=0
    try:
        for seed in (761,762):
            zero=np.zeros((4,8));nonzero=np.linspace(-.01,.01,32).reshape(4,8)
            rows=batch.evaluate([zero,zero,nonzero,nonzero],seed,-1,capture=True)
            count+=sum(r['steps'] for r in rows)
            reference=Path(f'artifacts/verification/temporal-exploration-20261103/deterministic/lateral-jab/seed-{seed}')
            metrics=json.loads((reference/'metrics.json').read_text());n=rows[0]['steps']
            assert rows[0]['fall']==metrics['physical_fall'] and not rows[0]['invalid']
            with np.load(reference/'traces.npz') as trace:
                for key in ('qpos','qvel','act'):
                    np.testing.assert_array_equal(rows[0]['trace'][key],trace[key][:n+1])
                for key in ('policy_observation','policy_action'):
                    np.testing.assert_array_equal(rows[0]['trace'][key],trace[key][:n])
                full=np.zeros_like(rows[0]['trace']['external_wrench'])
                ids=trace['external_body_ids'][:n] if 'external_body_ids' in trace else np.tile(metrics['disturbances']['body_ids'],(n,1))
                for step in range(n):
                    for body,wrench in zip(ids[step],trace['external_wrench'][step]):full[step,body]+=wrench
                np.testing.assert_array_equal(rows[0]['trace']['external_wrench'],full)
            for a,b in ((0,1),(2,3)):
                assert rows[a]['score']==rows[b]['score'] and rows[a]['fall']==rows[b]['fall']
                for key in rows[a]['trace']:np.testing.assert_array_equal(rows[a]['trace'][key],rows[b]['trace'][key])
            for key in ('qpos','qvel','act'):np.testing.assert_array_equal(rows[0]['trace'][key][:72],rows[2]['trace'][key][:72])
            for key in ('policy_observation','policy_action','external_wrench'):np.testing.assert_array_equal(rows[0]['trace'][key][:71],rows[2]['trace'][key][:71])
            assert not np.array_equal(rows[0]['trace']['policy_action'][71],rows[2]['trace']['policy_action'][71])
            assert rows[2]['offset_max']>0 and rows[2]['post_plan_offsets_exactly_zero']
            for i,row in enumerate(rows):
                np.savez_compressed(root/f'seed-{seed}-case-{i}.npz',**row.pop('trace'))
                assert not row['invalid'] and row['offset_max']<=.10000001
                pulses=row['applied_pulses'];assert len(pulses)==1 and pulses[0]['valid_intervals']==6
                np.testing.assert_allclose(pulses[0]['impulse_world_newton_seconds'],[0.,-6.,0.],atol=1e-12)
            # Reuse the same physical worlds after their differing endpoints.
            repeated=batch.evaluate([zero],seed,-1,capture=True)[0];count+=repeated['steps']
            with np.load(root/f'seed-{seed}-case-0.npz') as trace:
                for key in repeated['trace']:np.testing.assert_array_equal(repeated['trace'][key],trace[key])
            reports.append({'seed':seed,'zero_matches_completed_probe_exactly':True,'threaded_worlds_match_exactly':True,
                'reset_after_different_endpoint_exact':True,'unchanged_prefix_decisions':71,'rows':rows,
                'reference_trace_sha256':sha256(reference/'traces.npz')})
    finally:batch.close()
    assert all(torch.equal(v,before[k]) for k,v in student.policy.state_dict().items())
    report={'passed':True,'checks':reports,'physical_decisions':count,'elapsed_seconds':time.monotonic()-started,
        'checkpoint_sha256':pin['checkpoint_sha256'],'frozen_weights_exact':True,
        'scope':'Engineering plan/reset qualification only; no optimized teaching plan or learned controller.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
