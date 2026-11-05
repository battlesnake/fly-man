import unittest
import json
import numpy as np
from human_fly.credit_audit import terminal_samples


class CreditAuditTests(unittest.TestCase):
    def fixture(self):
        arrays={'reward':np.array([[1.],[2.],[100.],[200.],[300.]]),
                'value':np.zeros((5,1)), 'terminal':np.array([[False],[True],[False],[False],[False]]),
                'ended':np.array([[False],[True],[False],[True],[False]]),
                'episode_seed':np.array([[1],[1],[2],[2],[3]]),
                'recovery_prefix':np.ones((5,1),dtype=bool)}
        returns=np.array([[2.99],[2.],[-99.],[-99.],[-99.]])
        return arrays,returns

    def test_terminal_return_stops_before_reset_and_excludes_horizon(self):
        arrays,returns=self.fixture()
        report,rows=terminal_samples(arrays,returns,returns)
        self.assertEqual(report['terminal_episodes'],1)
        self.assertEqual(report['horizon_truncated_episodes'],1)
        self.assertEqual(report['terminal_frames'],2)
        self.assertEqual([r['terminal_sample_return'] for r in rows],[2.99,2.])
        self.assertEqual([r['seconds_before_terminal'] for r in rows],[.04,.02])
        self.assertTrue(all(r['episode_seed']==1 for r in rows))

    def test_bootstrap_leak_into_terminal_is_detected(self):
        arrays,returns=self.fixture();returns[0,0]+=1.
        with self.assertRaises(AssertionError):
            terminal_samples(arrays,returns,returns)

    def test_empty_terminal_sample_does_not_claim_verified_returns(self):
        arrays,returns=self.fixture();arrays['terminal'][:]=False
        report,rows=terminal_samples(arrays,returns,returns)
        self.assertIsNone(report['lambda_one_matches_independent_terminal_sums'])
        self.assertEqual(rows,[])

    def test_multiple_terminated_episodes_serialize_after_numpy_reset_index(self):
        arrays,returns=self.fixture();arrays['terminal'][3,0]=True
        returns[2:4,0]=[299.,200.]
        report,rows=terminal_samples(arrays,returns,returns)
        self.assertEqual(report['terminal_episodes'],2)
        self.assertEqual([r['index'] for r in rows],[0,1,2,3])
        json.dumps({'report':report,'samples':rows})


if __name__=='__main__':unittest.main()
