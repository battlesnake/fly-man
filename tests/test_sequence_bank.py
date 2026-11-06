import unittest
from pathlib import Path
import tempfile

import numpy as np

from human_fly.sequence_bank import case_spec, force_schedule, STRATA, HORIZON, FALL_TAIL
from human_fly.sequence_bank import digest, write_json
from scripts.collect_sequence_bank import verified_episodes


class SequenceBankSchedule(unittest.TestCase):
    def test_reproducible_cases_and_split(self):
        cases=[case_spec(i) for i in range(8000)]
        self.assertEqual(cases[113],case_spec(113))
        self.assertEqual({c['source_seed'] for c in cases},set(range(10,40)))
        self.assertEqual([sum(c['stratum']==s for c in cases) for s in STRATA],[2000]*4)
        self.assertTrue(all(50<=c['source_index']<=300 for c in cases))

    def test_pulse_boundaries_and_integral(self):
        for episode in (2,3,6,7):
            case=case_spec(episode);forces,bodies=force_schedule(case)
            expected=np.zeros(3)
            for pulse in case['pulses']:
                start=pulse['start_tick'];end=start+pulse['duration_ticks']
                np.testing.assert_array_equal(forces[start],pulse['force'])
                np.testing.assert_array_equal(forces[start-1],np.zeros(3))
                np.testing.assert_array_equal(forces[end],np.zeros(3))
                self.assertEqual(bodies[start],pulse['body'])
                expected+=np.asarray(pulse['force'])*pulse['duration_ticks']*.02
            np.testing.assert_allclose(forces.sum(0)*.02,expected,atol=1e-12)
            self.assertFalse(forces[HORIZON:].any())

    def test_calm_and_wind_bounds(self):
        calm,_=force_schedule(case_spec(0));wind,_=force_schedule(case_spec(1))
        self.assertEqual(calm.shape,(HORIZON+FALL_TAIL,3));self.assertFalse(calm.any())
        self.assertFalse(wind[:25].any());self.assertFalse(wind[200:].any())
        self.assertFalse(wind[:,2].any());self.assertLessEqual(abs(wind).max(),15)
        self.assertGreater(abs(wind).max(),0)
        np.testing.assert_array_equal(wind,force_schedule(case_spec(1))[0])

    def test_refuse_out_of_campaign_ids(self):
        for episode in (-1,8000):
            with self.assertRaises(ValueError):case_spec(episode)

    def test_incomplete_or_changed_shard_refuses_resume(self):
        with tempfile.TemporaryDirectory(prefix='sequence-bank-test-',dir='/home/mark/tmp/human-fly/tmp') as tmp:
            root=Path(tmp);folder=root/'episodes'/'00000';folder.mkdir(parents=True)
            write_json(folder/'started.json',{'episode':0})
            with self.assertRaises(ValueError):verified_episodes(root)
            (folder/'sequence.npz').write_bytes(b'fixture')
            write_json(folder/'metrics.json',{'episode':0,'completed':True,
                       'sequence_sha256':digest(folder/'sequence.npz')})
            self.assertEqual(set(verified_episodes(root)),{0})
            (folder/'sequence.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):verified_episodes(root)
