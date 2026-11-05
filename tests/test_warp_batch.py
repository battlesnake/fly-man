import copy
import dataclasses
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from human_fly.warp_batch import world_arrays,HostBatch,verify_states,state_failures


class FakeArray:
    def __init__(self,shape):self.shape=shape


class BatchInterfaceTests(unittest.TestCase):
    def test_failure_localization_preserves_other_worlds_and_reports_distinct_causes(self):
        values={'time':np.array([.02,.02,.02]),'overflow':np.zeros(3),
            **{k:np.zeros((3,3)) for k in ('qpos','qvel','qacc','act')}}
        values['qpos'][0,0]=np.nan;values['qvel'][1,0]=1001.;values['time'][1]=0.
        faults=state_failures(values,np.full(3,.02))
        self.assertEqual(faults,{0:['nonfinite_qpos'],1:['clock_error','excessive_speed']})
        self.assertTrue(np.isnan(values['qpos'][0,0]));self.assertEqual(values['qvel'][1,0],1001.)
    def test_schema_distinguishes_single_world_from_global_and_disabled_arrays(self):
        @dataclasses.dataclass
        class Data:
            qpos: FakeArray(('nworld','nq'))
            nacon: FakeArray((1,))
            disabled: FakeArray(('nworld','nv'))
        data=Data(FakeArray((1,85)),FakeArray((1,)),FakeArray((0,85)))
        self.assertEqual([name for name,_ in world_arrays(data,SimpleNamespace(array=FakeArray))],['qpos'])

    def test_reset_preserves_other_world_clock_episode_and_wind_rng(self):
        base=SimpleNamespace(dt=.02,pelvis_id=0,
            model=SimpleNamespace(body=lambda name:SimpleNamespace(id=1 if name=='thoracic7' else 0)),
            data=SimpleNamespace(time=0.,xipos=np.zeros((2,3)),xpos=np.zeros((2,3)),
                xmat=np.tile(np.eye(3).reshape(1,9),(2,1)),xfrc_applied=np.zeros((2,6))))
        records=[{'seed':i,'initial_reference_time':.1*i,'trajectory_index':0,
                  'disturbance':{'wind':{'max_newtons':5}}} for i in (660,661)]
        with patch('human_fly.warp_batch.CycleFrame'):
            batch=HostBatch(base,None,records)
        for _ in range(10):
            batch.tick()
            for i,d in enumerate(batch.disturbances):
                base.data.time=batch.elapsed[i];d.apply()
        original=copy.deepcopy(batch.disturbances[1].rng.bit_generator.state)
        wind=batch.disturbances[1].wind.copy();clock=batch.elapsed.copy()
        replacement={**records[0],'seed':679}
        batch.reset(0,replacement)
        self.assertEqual(batch.disturbances[1].rng.bit_generator.state,original)
        np.testing.assert_array_equal(batch.disturbances[1].wind,wind)
        self.assertEqual(batch.elapsed[1],clock[1]);self.assertEqual(batch.steps[1],10)
        np.testing.assert_array_equal(batch.episodes,[1,0]);self.assertEqual(batch.elapsed[0],0)
        self.assertEqual(batch.disturbances[0].seed,679+73471)
        np.testing.assert_array_equal(batch.disturbances[0].wind,0.)

    def test_invalid_world_cannot_be_hidden_by_others(self):
        valid={'time':np.array([.02,.02]),'overflow':np.zeros(2),
               **{k:np.zeros((2,3)) for k in ('qpos','qvel','qacc','act')}}
        verify_states(valid,np.array([.02,.02]))
        for field,value in (('qpos',np.nan),('qvel',1001.),('overflow',1.),('time',0.)):
            sample={k:v.copy() for k,v in valid.items()};sample[field][1]=value
            with self.subTest(field=field),self.assertRaises(RuntimeError):
                verify_states(sample,np.array([.02,.02]))
