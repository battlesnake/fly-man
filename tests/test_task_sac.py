import copy
import unittest
import torch

from human_fly.task_sac import TaskSAC, bellman_target
import test_task_graph_actor as actor_fixture


class TaskSACTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):actor_fixture.TaskGraphActorTest.setUpClass()

    def make(self):
        return TaskSAC(actor_fixture.TaskGraphActorTest().make(),seed=71103,widths=(16,8))

    def batch(self):
        rng=torch.Generator().manual_seed(71104)
        return dict(observation=torch.randn(4,2304,generator=rng),next_observation=torch.randn(4,2304,generator=rng),
            executed_group=torch.zeros(4,138),reward=torch.ones(4,1),terminated=torch.tensor([[False],[False],[True],[False]]))

    def test_physical_terminal_only_removes_bootstrap(self):
        result=bellman_target(torch.ones(3,1),torch.tensor([[False],[True],[False]]),
            torch.full((3,1),4.),torch.full((3,1),2.),gamma=.5,alpha=.25)
        torch.testing.assert_close(result,torch.tensor([[2.75],[1.],[2.75]]),rtol=0,atol=0)
        # Row3 represents an external truncation with a real next observation.

    def test_update_leaves_targets_gradient_free_and_critics_unfrozen(self):
        learner=self.make();old=copy.deepcopy(learner.target.state_dict())
        learner.update(self.batch())
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in learner.target.parameters()))
        self.assertTrue(all(p.requires_grad and p.grad is None for p in learner.critic.parameters()))
        for name,p in learner.target.named_parameters():
            expected=torch.lerp(old[name],learner.critic.state_dict()[name],learner.tau)
            torch.testing.assert_close(p,expected,rtol=0,atol=0)

    def test_restore_rejects_changed_reward_discount_or_normalization(self):
        learner=self.make();snapshot=learner.snapshot()
        changed=copy.deepcopy(snapshot);changed['config']['gamma']=.5
        with self.assertRaisesRegex(ValueError,'configuration'):learner.restore(changed)
        changed=copy.deepcopy(snapshot);changed['target']['mean'][0]=1
        with self.assertRaisesRegex(ValueError,'target.mean'):learner.restore(changed)


if __name__=='__main__':unittest.main()
