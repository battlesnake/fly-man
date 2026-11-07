import copy
import unittest
import numpy as np

from scripts.build_mobility_review import align_commands, enrich_clip, select_cases


class MobilityViewerTests(unittest.TestCase):
    def test_initial_and_poststep_commands_and_shift_refusal(self):
        t=np.array([0,.02,.04]);v=np.array([[.5,0],[0,-.25]])
        self.assertEqual(align_commands(t,v,t[1:]),[None,[.5,0,0],[0,-.25,0]])
        self.assertEqual(align_commands([0],np.empty((0,2)),[]),[None])
        for badtime in ([0,.02],[.02,.05]):
            with self.assertRaises(AssertionError):align_commands(t,v,badtime)
        with self.assertRaises(ValueError):align_commands(t,[[0,0]],[.02])
        with self.assertRaises(ValueError):align_commands(t,[[np.nan,0],[0,0]],t[1:])

    def test_full_tail_and_heading_missingness_preserved(self):
        c=dict(time=[0,.02,.04],model=[[[0,0,0],[0,1,0]],[[0,0,0],[-1,0,0]],[[0,0,0],[0,0,0]]],names=['femur_r','femur_l'],fallTime=.02)
        enrich_clip(c,[[.2,0],[.1,.1]],[.02,.04],evidence='fixture')
        self.assertEqual(len(c['time']),3);self.assertEqual(c['fallTime'],.02)
        self.assertAlmostEqual(c['heading'][0],0);self.assertAlmostEqual(c['heading'][1],np.pi/2);self.assertIsNone(c['heading'][2])

    def test_selection_distinguishes_acquisition_falls_and_invalids(self):
        rows=[]
        for i in range(3):
            rows.append(dict(case=dict(id=str(i),mobility_family='transitions'),mobility_metrics=dict(acquisition=dict(acquisition_success=i==0)),first_failure_time=1. if i==1 else None,invalid={'fixture':True} if i==2 else None,outcome=dict(time=i+1)))
        selected=select_cases(rows)
        self.assertEqual(set(selected),{'0','1','2'})
        self.assertIn('first acquisition success',selected['0']);self.assertIn('longest fall',selected['1']);self.assertIn('first invalid',selected['2'])


if __name__=='__main__':unittest.main()
