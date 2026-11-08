from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from human_fly.warp_resident_reset import ResidentResetBank


class AdapterTests(unittest.TestCase):
    def fixture(self, fail=False):
        events=[]
        fields={'qpos':torch.arange(6.).reshape(3,2)}
        data=SimpleNamespace(nworld=3,nacon=torch.tensor([3],dtype=torch.int32),
            contact=SimpleNamespace(worldid=torch.tensor([0,1,2],dtype=torch.int32)))
        def from_torch(mask, dtype):
            self.assertEqual(dtype,torch.bool);events.append('mask_view');return mask
        wp=SimpleNamespace(bool=torch.bool,to_torch=lambda x:x,from_torch=from_torch,
                           synchronize=lambda:events.append('warp_sync'))
        def reset(model,target,reset):
            events.append('reset');self.assertIs(target,data)
            fields['qpos'][reset]=0;data.nacon.zero_()
            if fail:raise RuntimeError('upstream partial failure')
        mjw=SimpleNamespace(reset_data=reset)
        with patch('human_fly.warp_resident_reset.world_arrays',return_value=fields.items()):
            bank=ResidentResetBank(wp,mjw,object(),data,{'qpos':torch.tensor([[20.,21.]])},
                                   max_temporary_bytes=10000)
        bank._sync_torch=lambda:events.append('torch_sync')
        events.clear()
        return bank,fields,data,events

    def test_cross_library_order_and_zero_copy_destination(self):
        bank,fields,data,events=self.fixture()
        bank.reset(torch.tensor([0]),torch.tensor([0]))
        self.assertEqual(events,['warp_sync','torch_sync','mask_view','reset','warp_sync','torch_sync'])
        self.assertEqual(fields['qpos'].tolist(),[[20.,21.],[2.,3.],[4.,5.]])
        self.assertEqual(data.contact.worldid.tolist(),[-1,1,2])
        self.assertEqual(data.nacon.tolist(),[3])

    def test_partial_failure_latches_no_second_upstream_call(self):
        bank,fields,data,events=self.fixture(fail=True)
        with self.assertRaisesRegex(RuntimeError,'partial failure'):
            bank.reset(torch.tensor([0]),torch.tensor([0]))
        with self.assertRaisesRegex(RuntimeError,'failed previously'):
            bank.reset(torch.tensor([0]),torch.tensor([0]))
        self.assertEqual(events.count('reset'),1)
        self.assertEqual(data.nacon.tolist(),[0])

    def test_schema_refusal_before_views_or_upstream_work(self):
        wp=SimpleNamespace(synchronize=lambda:self.fail('Unexpected synchronization'))
        with patch('human_fly.warp_resident_reset.world_arrays',return_value=[('qpos',object())]):
            with self.assertRaisesRegex(ValueError,'schema'):
                ResidentResetBank(wp,object(),object(),object(),{},max_temporary_bytes=100)
