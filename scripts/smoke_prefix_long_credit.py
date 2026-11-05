"""Actual lambda=1 engineering updates with labeled collapse/truncation boundaries."""
import json
import sys
from unittest.mock import patch
from scripts.smoke_prefix_ppo import InjectedPrefix
from human_fly.vector_ppo import main


class CreditPrefix(InjectedPrefix):
    def step(self,action):
        result=super().step(action)
        if '--resume' not in sys.argv and self.test_calls==13:
            world=1
            assert not result[2][world] and not result[3][world]
            # Engineering time limit at a valid actual state. The learner must
            # bootstrap its value, then stop propagating advantages past reset.
            result[3][world]=True
            result[4][world]['truncated']=True
            result[4][world]['engineering_truncation']=True
            self.completed.append(result[4][world])
            self.needs_reset[world]=True
            (self.output.parent/'engineering-truncation.json').write_text(json.dumps({
                'injected':True,'learner_vector_step':13,'world':world,
                'scope':'Artificial engineering time limit at a valid state; not physical recovery.'},indent=2)+'\n')
        return result


if __name__=='__main__':
    with patch('human_fly.prefix_recovery.PrefixRecovery',CreditPrefix):main()
