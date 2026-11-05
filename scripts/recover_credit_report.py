"""Finish only the failed JSON analysis of an already complete frozen collection."""
import json
import hashlib
import fcntl
from pathlib import Path
import shutil
import numpy as np
from human_fly.credit_audit import terminal_samples


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def main():
    root=Path('artifacts/verification/recovery-credit-20261103')
    assert not (root/'report.json').exists()
    failure=json.loads((root/'failure.json').read_text())
    assert failure['learner_decisions']==8192 and 'int64 is not JSON serializable' in failure['error']
    with np.load(root/'transitions.npz') as archive:
        arrays={k:archive[k] for k in archive.files}
    with np.load(root/'incomplete-transitions.npz') as archive:
        for key in archive.files:np.testing.assert_array_equal(arrays[key],archive[key])
    assert arrays['reward'].shape==(2048,4)
    assert all(np.isfinite(a).all() for a in arrays.values())
    analysis,samples=terminal_samples(arrays,arrays['lambda_one_returns'],arrays['gae_returns'])
    episodes=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
    assert len(episodes)==int(arrays['ended'].sum())
    assert all('numerical_failure' not in r for r in episodes)
    assert sum(r['terminated'] for r in episodes)==analysis['terminal_episodes']
    seen={}
    for i in range(2048):
        for world in range(4):
            seed=int(arrays['episode_seed'][i,world])
            if seed in seen:continue
            prefix=bool(arrays['recovery_prefix'][i,world])
            before=float(arrays['time'][i,world]-.02)
            count=round(before/.02) if prefix else 0
            assert (prefix and count in (100,140,180,250)) or (not prefix and abs(before)<1e-8)
            seen[seed]={'prefix':prefix,'initialization_decisions':count}
    for row in episodes:
        record=row['record'];initial=seen[record['seed']]
        assert initial['initialization_decisions']==record.get('initialization_decisions',0)
    counters={'returned_decisions':8192,'valid_physical_transitions':8192,'numerical_terminals':0,
        'physical_falls':sum(r['physical_fall'] is not None for r in episodes),
        'training_collapses':sum(r.get('training_collapse') is not None for r in episodes),
        'observed_prefix_resets':sum(r['prefix'] for r in seen.values()),
        'observed_prefix_initialization_decisions':sum(r['initialization_decisions'] for r in seen.values()),
        'unobserved_final_resets_possible':bool(arrays['ended'][-1].any()),
        'scope':'Reconstructed from saved transitions/episode ledger. Initialization counts include only episodes observed by the learner; any reset after the final transition is excluded.'}
    log=Path('artifacts/runtime/recovery-credit-20261103-console.log')
    progress=[json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"learner_decisions":')]
    assert progress[-1]['learner_decisions']==8192
    report={'completed':True,'checkpoint_sha256':'e5bd9861b001a4f24bd8db0e3c888f54466e5a6415c33b2f48a60ad3f43b8d59',
        'actor_and_critic_unchanged':True,
        'freeze_evidence':'Archived collection source checks all actor/critic tensors before writing complete transitions.npz; the subsequent JSON serialization failed. No optimizer was instantiated.',
        'collector_seed':3721,'action_seed':3722,'learner_decisions':8192,'collector_counters':counters,
        'collection_last_progress_elapsed_seconds':progress[-1]['elapsed_seconds'],
        'serialization_failure_preserved':str(root/'failure.json'),'new_physical_decisions_for_repair':0,
        'transitions_sha256':sha256(root/'transitions.npz'),'episodes_sha256':sha256(root/'episodes.jsonl'),**analysis}
    shutil.copy2('human_fly/credit_audit.py',root/'analysis-source-fixed.py')
    shutil.copy2(__file__,root/'repair-source.py')
    (root/'terminal-samples.json').write_text(json.dumps(samples)+'\n')
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    root=Path('artifacts/verification/recovery-credit-20261103')
    with (root/'analysis-repair.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'report.json').exists():
            existing=json.loads((root/'report.json').read_text())
            assert existing['completed'] and existing['new_physical_decisions_for_repair']==0
            assert existing['transitions_sha256']==sha256(root/'transitions.npz')
            print('Existing completed analysis verified; no collection or analysis repeated.',flush=True)
        else:
            main()
