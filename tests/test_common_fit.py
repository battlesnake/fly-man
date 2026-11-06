import copy
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from human_fly.common_fit import CommonFit, SequenceWindows
from human_fly.common_students import CommonStudent, tensor_differences


class SharedSequenceFit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        rng=np.random.default_rng(604)
        self.episodes=[(rng.normal(size=(n,2304)).astype('f'),rng.uniform(-1,1,(n,138)).astype('f'))
                       for n in (7,11)]
        self.bank=SequenceWindows(self.episodes,'test-fixture',context=3,targets=4)

    def learner(self,kind):
        actor=CommonStudent(kind,self.groups,np.zeros(2289),np.ones(2289),seed=71,
                            mlp_widths=(12,8),hidden=8)
        return CommonFit(actor,self.bank,batch_size=2)

    def test_windows_no_episode_crossing_context_or_padding_loss(self):
        x,y,mask,selection=self.bank.sample(torch.Generator().manual_seed(9),100)
        for i,(episode,start,anchor,stop) in enumerate(selection):
            self.assertGreaterEqual(anchor-start,0);self.assertLessEqual(anchor-start,3)
            np.testing.assert_array_equal(x[i,:stop-start],self.episodes[episode][0][start:stop])
            np.testing.assert_array_equal(y[i,:stop-start],self.episodes[episode][1][start:stop])
            self.assertEqual(int(mask[i].sum()),stop-anchor)
            self.assertFalse(mask[i,:anchor-start].any());self.assertFalse(mask[i,stop-start:].any())
            self.assertFalse(x[i,stop-start:].any())

    def test_actual_optimizer_and_sampler_continuation(self):
        for kind in ('mlp','gru'):
            a=self.learner(kind);a.update();saved=a.checkpoint();a.update();expected=a.checkpoint()
            b=self.learner(kind);b.restore(saved)
            self.assertEqual(tensor_differences(saved,b.checkpoint()),[])
            b.update();self.assertEqual(tensor_differences(expected,b.checkpoint()),[])
            # Restore must not mutate the original snapshot via optimizer aliases.
            c=self.learner(kind);c.restore(saved)
            self.assertEqual(tensor_differences(saved,c.checkpoint()),[])

    def test_changed_bank_or_fixed_normalization_is_refused(self):
        a=self.learner('mlp');a.update();saved=a.checkpoint()
        for field in ('bank_sha256','context'):
            changed=copy.deepcopy(saved);changed[field]='changed'
            with self.assertRaises(ValueError):a.restore(changed)
        changed=copy.deepcopy(saved);changed['state_dict']['mean'][0]+=1
        with self.assertRaisesRegex(ValueError,'fixed actor buffer'):a.restore(changed)


if __name__=='__main__':unittest.main()
