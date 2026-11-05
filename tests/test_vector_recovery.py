import unittest
import numpy as np
from human_fly.ppo import advantages
from human_fly.warp_recovery import training_disturbances,decoded_ground


class VectorRecoveryTests(unittest.TestCase):
    def test_vector_gae_resets_and_bootstraps_are_independent(self):
        rng=np.random.default_rng(14);r,v,nv=[rng.normal(size=(9,4)).astype(np.float32) for _ in range(3)]
        terminal=np.zeros((9,4),bool);ended=terminal.copy()
        terminal[3,0]=True;ended[3,0]=True;ended[6,2]=True;terminal[8,3]=True;ended[8,3]=True
        a,b=advantages(r,v,nv,terminal,ended)
        for i in range(4):
            ai,bi=advantages(r[:,i],v[:,i],nv[:,i],terminal[:,i],ended[:,i])
            np.testing.assert_array_equal(a[:,i],ai);np.testing.assert_array_equal(b[:,i],bi)
        changed=r.copy();changed[4:,0]+=1e5
        ac,_=advantages(changed,v,nv,terminal,ended)
        np.testing.assert_array_equal(ac[:4,0],a[:4,0]);np.testing.assert_array_equal(ac[:,1:],a[:,1:])

    def test_seeded_push_coverage_and_actual_force_bounds(self):
        rows=[training_disturbances(s) for s in range(100)]
        self.assertEqual(rows,[training_disturbances(s) for s in range(100)])
        self.assertTrue(30<sum(bool(r) for r in rows)<70)
        durations=set();locations=set()
        for row in rows:
            end=0.
            for p in row.get('pushes',[]):
                self.assertGreater(p['start_seconds'],end)
                self.assertLessEqual(np.linalg.norm(p['force_world_newtons']),100.000001)
                self.assertAlmostEqual(p['start_seconds']/.02,round(p['start_seconds']/.02))
                self.assertEqual(p['force_world_newtons'][2],0.)
                end=p['start_seconds']+p['duration_seconds'];durations.add(p['duration_seconds']);locations.add(p['location'])
        self.assertEqual(durations,{.08,.12,.3,.6});self.assertEqual(len(locations),4)


if __name__=='__main__':unittest.main()
