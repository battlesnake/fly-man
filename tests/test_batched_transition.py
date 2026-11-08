import unittest
import torch
from human_fly.batched_transition import finish_step
from human_fly.batched_task import advantages


class TransitionTests(unittest.TestCase):
    def inputs(self):
        return dict(actual_next_observation=torch.tensor([[10.,1.],[20.,2.],[30.,3.]]),
            reward=torch.ones(3),terminated=torch.tensor([True,False,False]),
            truncated=torch.tensor([False,True,False]),completed_ticks=torch.tensor([4,10,7]),
            episode_ids=torch.tensor([0,2,5]),memory=torch.arange(12,dtype=torch.float32).reshape(3,4))

    def test_timeout_uses_actual_next_state_before_aliasing_reset(self):
        data=self.inputs(); backing=data['actual_next_observation']; calls=[]
        def value(obs):
            calls.append('value');return obs[:,0]
        def reset(indices):
            calls.append('reset');self.assertEqual(indices.tolist(),[0,1])
            backing[indices]=1000
            return backing[indices]
        before_memory=data['memory'].clone()
        result=finish_step(**data,value_fn=value,reset_fn=reset)
        self.assertEqual(calls,['value','reset'])
        torch.testing.assert_close(result.actual_next_observation[:,0],torch.tensor([10.,20.,30.]))
        torch.testing.assert_close(result.next_value,torch.tensor([0.,20.,30.]))
        torch.testing.assert_close(result.observation_for_next_action[:,0],torch.tensor([1000.,1000.,30.]))
        self.assertEqual(result.episode_ticks.tolist(),[0,0,7])
        self.assertEqual(result.episode_ids.tolist(),[1,3,5])
        torch.testing.assert_close(data['memory'],before_memory,rtol=0,atol=0)
        torch.testing.assert_close(result.memory_for_next_action[:2],torch.zeros(2,4))
        torch.testing.assert_close(result.memory_for_next_action[2],before_memory[2])
        adv,_=advantages(result.reward[None],torch.zeros(1,3),result.next_value[None],
                         result.terminated[None],result.truncated[None],gamma=1,lam=1)
        torch.testing.assert_close(adv,torch.tensor([[1.,21.,31.]]))

    def test_no_finished_worlds_do_not_call_reset(self):
        data=self.inputs();data['terminated'].zero_();data['truncated'].zero_()
        result=finish_step(**data,value_fn=lambda x:x[:,0],reset_fn=lambda _:self.fail('Unexpected reset'))
        torch.testing.assert_close(result.observation_for_next_action,data['actual_next_observation'])
        result.observation_for_next_action[0,0]=-99
        self.assertEqual(float(data['actual_next_observation'][0,0]),10.)

    def test_world_permutation_preserves_independent_results(self):
        data=self.inputs();order=torch.tensor([2,0,1])
        def run(d):return finish_step(**d,value_fn=lambda x:x.sum(1),reset_fn=lambda i:torch.zeros(len(i),2))
        one=run(data);two=run({k:v[order] for k,v in data.items()})
        for field in one.__dataclass_fields__:
            torch.testing.assert_close(getattr(two,field),getattr(one,field)[order],rtol=0,atol=0)

    def test_invalid_input_refuses_before_any_callbacks(self):
        for key in ('actual_next_observation','reward','memory'):
            data=self.inputs();data[key].flatten()[0]=float('nan')
            with self.assertRaises(ValueError):
                finish_step(**data,value_fn=lambda _:self.fail('Value called'),reset_fn=lambda _:self.fail('Reset called'))
        data=self.inputs();data['truncated'][0]=True
        with self.assertRaises(ValueError):
            finish_step(**data,value_fn=lambda _:self.fail('Value called'),reset_fn=lambda _:self.fail('Reset called'))

    def test_bad_value_and_reset_failures_propagate(self):
        with self.assertRaises(ValueError):
            finish_step(**self.inputs(),value_fn=lambda _:torch.full((3,),float('nan')),
                        reset_fn=lambda _:self.fail('Reset called'))
        with self.assertRaisesRegex(RuntimeError,'partial reset'):
            finish_step(**self.inputs(),value_fn=lambda x:x[:,0],
                        reset_fn=lambda _:(_ for _ in ()).throw(RuntimeError('partial reset')))
        with self.assertRaises(ValueError):
            finish_step(**self.inputs(),value_fn=lambda x:x[:,0],reset_fn=lambda _:torch.zeros(1,2))

if __name__=='__main__':unittest.main()
