import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.build_common_student_review import clip_for, select_cases


class SavedViewerTests(unittest.TestCase):
    def test_selection_keeps_case_pairing_and_explicit_invalids(self):
        def row(cid, t, reason):
            return {'case': {'id': cid, 'condition': 'calm'},
                    'outcome': {'time': t, 'event': reason != 'horizon', 'reason': reason},
                    'invalid': {} if reason == 'invalid' else None}
        reviews = {'graph': {'rows': [row('calm-000', 30, 'horizon'), row('calm-001', 9, 'physical_fall')]},
                   'mlp': {'rows': [row('calm-000', 1, 'physical_fall'), row('calm-001', 29, 'physical_fall'), row('calm-002', 2, 'invalid')]}}
        chosen = select_cases(reviews)
        self.assertEqual(set(chosen), {'calm-000','calm-001','calm-002'})
        self.assertIn('longest', chosen['calm-001'][0])
        self.assertIn('invalid', chosen['calm-002'][0])

    def test_force_interval_load_lag_and_maximum_fall_tail(self):
        # Full 30-second task plus 1.5-second fall tail has one more frame than commands.
        # The initial frame has no previous contact sample; the final frame has no next force.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'cases'/'back-000';folder.mkdir(parents=True)
            n=1576;time=np.arange(n)*.02
            points=np.zeros((n,3,3));points[:,0,2]=1.;points[:,1,2]=1.3;points[:,2,2]=1.2
            force=np.zeros((n-1,3));force[100:110,0]=100
            np.savez(folder/'traces.npz',time=time,model_markers=points,
                     marker_names=['pelvis','sternum','humerus_r'],force=force,
                     foot_load_time=time[1:]-.002,foot_load=np.full((n-1,2),50.),
                     com=np.zeros((n,3)),com_velocity=np.zeros((n,3)),angular_momentum=np.zeros((n,3)),
                     foot_positions=np.zeros((n,2,3)),toe_heel_clearance=np.zeros((n,2,2)))
            case=dict(id='back-000',condition='back',source_seed=40,source_index=100,
                      pulses=[dict(start_tick=100,duration_ticks=10,body='humerus_r',force=[100.,0.,0.])])
            row=dict(case=case,applied_impulse_Ns=[20,0,0],outcome=dict(event=True,reason='physical_fall'),
                     first_failure_time=30.,forward_progress_m=20.)
            clip=clip_for('graph-160000-1',dict(folder=root,by_id={'back-000':row}),'back-000',root/'viewer')
            m=clip['mechanics']
            self.assertEqual(len(m['forceOrigin']),n)
            self.assertEqual(m['load'][0],[None,None]);self.assertEqual(m['load'][1],[50,50])
            self.assertEqual(m['force'][99],[0,0,0]);self.assertEqual(m['force'][100],[100,0,0])
            self.assertEqual(m['force'][110],[0,0,0]);self.assertEqual(m['force'][-1],[0,0,0])
            self.assertEqual(m['forceOrigin'][100],[0,0,1.2])
            self.assertEqual(clip['time'][-1],31.5)


if __name__=='__main__':unittest.main()
