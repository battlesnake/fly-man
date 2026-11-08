"""One new driver integration check on tiny synthetic CPU data; no bank inference."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from human_fly.common_data_packing import digest
from human_fly.common_fit import CommonFit, SequenceWindows
from human_fly.common_students import CommonStudent, tensor_differences
from human_fly.imitation_baseline import evaluate as real_evaluate, SPLIT
from scripts import train_imitation_baseline as driver

class DriverTests(unittest.TestCase):
    def test_partial_loss_pass_and_optimizer_resume_match_continuous(self):
        torch.set_num_threads(1)
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        x=np.ones((32,2304),np.float32); y=np.zeros((32,138),np.float32)
        parts={name:[dict(episode=i,offset=2*i,rows=2,source_sha256=name,stratum='calm')
                     for i in range(lo,lo+8)] for name,lo in [('train',0),('validation',8)]}
        def make(*_, **kwargs):
            actor=CommonStudent('mlp',groups,np.zeros(2289,np.float32),np.ones(2289,np.float32),seed=kwargs['seed'],mlp_widths=(16,8))
            return CommonFit(actor,SequenceWindows([(x[:16],y[:16])],'synthetic-train-only',context=0,targets=2))
        with tempfile.TemporaryDirectory(prefix='driver-') as folder:
            root=Path(folder); verified=root/'verified.json';verified.write_text('{"passed":true}')
            config=dict(version='fresh-imitation-mlp-v1',declared_before_training=True,device='cpu',seed=81108003,
                source_sha256={},pause_sha256={},split_sha256=digest(SPLIT/'report.json'),integration_verified=str(verified),
                integration_verified_sha256=digest(verified),target_updates=3,evaluate_updates=[0,3])
            a=root/'a.json';b=root/'b.json'
            for p in (a,b):p.write_text(json.dumps(config))
            def run(config_path,output,resume=None,partial=False):
                clock=[0.]
                def evaluate(*args,**kwargs):
                    result=real_evaluate(*args,**kwargs)
                    if partial:clock[0]+=20.
                    return result
                argv=['driver','--config',str(config_path),'--output',str(output),'--seconds','30']
                if resume:argv+=['--resume',str(resume)]
                with patch('sys.argv',argv),patch.object(driver,'load_data',return_value=(dict(partitions=parts),x,y)),patch.object(driver,'make_learner',side_effect=make),patch.object(driver,'evaluate',side_effect=evaluate),patch.object(driver.time,'monotonic',side_effect=lambda:clock[0]):
                    driver.main()
            run(a,root/'part1',partial=True)
            initial=json.loads((root/'part1/result.json').read_text())
            self.assertEqual(initial['reason'],'ordinary-deadline')
            self.assertEqual(initial['diagnostics']['active']['state']['cursor'],4)
            run(a,root/'part2',root/'part1/checkpoint.pt')
            run(b,root/'whole')
            for name in ('part2','whole'):
                result=json.loads((root/name/'result.json').read_text())
                self.assertTrue(result['complete']);self.assertEqual(result['updates'],3)
            one=torch.load(root/'part2/checkpoint.pt',weights_only=True)
            two=torch.load(root/'whole/checkpoint.pt',weights_only=True)
            self.assertEqual(tensor_differences(one,two),[])
            self.assertEqual(json.loads((root/'part2/loss-0-train.json').read_text()),json.loads((root/'whole/loss-0-train.json').read_text()))

if __name__=='__main__':unittest.main()
