from contextlib import contextmanager
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from human_fly.common_fit import CommonFit, SequenceWindows
from human_fly.common_students import CommonStudent, tensor_differences
from human_fly.imitation_baseline import evaluate

class Counter:
    def __init__(self): self.blocks=0
    @contextmanager
    def block(self):
        self.blocks+=1
        yield

class PacingTests(unittest.TestCase):
    def test_pacing_boundaries_preserve_update_and_evaluation(self):
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        def actor(): return CommonStudent('mlp',groups,np.zeros(2289,np.float32),np.ones(2289,np.float32),seed=3,mlp_widths=(16,8))
        x=np.ones((3,2304),np.float32); y=np.zeros((3,138),np.float32)
        bank=SequenceWindows([(x,y)],'fixture',context=0,targets=2)
        counter=Counter()
        a=CommonFit(actor(),bank); b=CommonFit(actor(),bank,pacer=counter)
        self.assertEqual(a.update(),b.update())
        self.assertEqual(counter.blocks,1)
        self.assertEqual(tensor_differences(a.checkpoint(),b.checkpoint()),[])
        rows=[dict(offset=0,rows=3,source_sha256='fixture',stratum='calm')]
        before=counter.blocks
        expected=evaluate(a.actor,x,y,rows,chunk=2)
        actual=evaluate(b.actor,x,y,rows,chunk=2,pacer=counter)
        self.assertEqual(actual['metrics'],expected['metrics'])
        self.assertEqual(counter.blocks-before,2)

    def test_fixed_engineering_route_does_not_admit_training(self):
        from human_fly import runtime
        from scripts.imitation_cuda_runtime import MODULE, arguments
        args=arguments()
        self.assertTrue(args.gpu_daytime)
        self.assertFalse(args.gpu or args.overnight)
        self.assertEqual((args.gpu_work_ms,args.gpu_pause_ms,args.seconds),(5.,10.,120.))
        old=runtime.PACED_MODULES.copy()
        with patch.object(runtime,'PACED_MODULES',old|{MODULE}):
            runtime.require_paced_entrypoint(args.command)
            with self.assertRaises(ValueError):
                runtime.require_paced_entrypoint(['python','-m','scripts.train_common_student'])
        self.assertEqual(runtime.PACED_MODULES,old)

if __name__=='__main__': unittest.main()
