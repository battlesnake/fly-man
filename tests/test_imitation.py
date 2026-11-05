import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from human_fly.imitation import Student, load_demonstrations, load_datasets, losses, train
from human_fly.dagger import query_action


class ResumeTests(unittest.TestCase):
    def test_preallocated_loader_preserves_multiple_root_order_and_rejects_bad_counts(self):
        with tempfile.TemporaryDirectory(dir='/home/mark/tmp/human-fly/tmp') as directory:
            roots=[Path(directory)/name for name in ('a','b')]
            expected=[]
            for root,seed in zip(roots,(10,20)):
                episode=root/f'seed-{seed}'; episode.mkdir(parents=True)
                (episode/'metrics.json').write_text(json.dumps(
                    {'mode':'teacher','kinematic_play':False,'seed':seed,'steps':3}))
                x=np.arange(12,dtype=np.float32).reshape(3,4)+seed
                np.savez(episode/'traces.npz',policy_observation=x,policy_action=x[:,:2])
                expected.append(x)
            x,y,provenance=load_datasets(roots)
            np.testing.assert_array_equal(x.numpy(),np.concatenate(expected))
            np.testing.assert_array_equal(y.numpy(),np.concatenate(expected)[:,:2])
            self.assertEqual([r['seed'] for r in provenance],[10,20])
            bad=roots[1]/'seed-20/metrics.json'
            metrics=json.loads(bad.read_text()); metrics['steps']=4
            bad.write_text(json.dumps(metrics))
            with self.assertRaises(ValueError):
                load_datasets(roots)

    def test_region_balancing_changes_training_cost_without_redefining_plain_error(self):
        prediction = torch.zeros((2,700),requires_grad=True)
        target = torch.ones((2,700)); target[:,:100] = 3
        weights = torch.full((700,),.5*700/600); weights[:100] = .5*700/100
        weighted,_ = losses(prediction,target,weights)
        plain,_ = losses(prediction,target)
        self.assertAlmostEqual(float(weighted.detach()),5.,places=5)
        self.assertAlmostEqual(float(plain.detach()),(100*9+600)/700,places=5)
        weighted.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_nondefault_body_dimensions_survive_training_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory(dir="/home/mark/tmp/human-fly/tmp") as directory:
            root = Path(directory)
            rng = np.random.default_rng(13)
            for split, seed in (("train", 10), ("validation", 100)):
                episode = root / split / f"seed-{seed}"
                episode.mkdir(parents=True)
                (episode/'metrics.json').write_text(json.dumps(
                    {"mode":"teacher", "kinematic_play":False, "seed":seed}))
                np.savez(episode/'traces.npz',
                         policy_observation=rng.normal(size=(8, 13)).astype('float32'),
                         policy_action=rng.normal(size=(8, 7)).astype('float32'))
            args = argparse.Namespace(kind='mlp', seed=0, batch=4, report_every=1,
                                      learning_rate=None, train_data=root/'train',
                                      validation_data=root/'validation', steps=1,
                                      resume=None, output=root/'trained')
            with redirect_stdout(io.StringIO()):
                train(args)
            student = Student(root/'trained/checkpoint-000001.pt')
            action, _ = student.predict(np.zeros(13, dtype='float32'))
            self.assertEqual(action.shape, (7,))
            self.assertTrue(np.isfinite(action).all())
            self.assertEqual(student.policy.config, {'observation_dim':13, 'action_dim':7})

    def test_teacher_query_labels_are_not_executed_student_actions(self):
        class Policy:
            def __init__(self, action):
                self.action = np.array(action, dtype=np.float32)
            def predict(self, observation, deterministic):
                self.observed = observation.copy()
                return self.action, None
        teacher, student = Policy([.7, -.2]), Policy([-.6, .1])
        observation = np.array([1., 2., 3.], dtype=np.float32)
        target, candidate, applied, selected = query_action(
            teacher, student, observation, np.random.default_rng(0), 0.)
        self.assertFalse(selected)
        np.testing.assert_array_equal(applied, candidate)
        np.testing.assert_array_equal(teacher.observed, student.observed)
        self.assertFalse(np.array_equal(applied, target))
        with tempfile.TemporaryDirectory(dir="/home/mark/tmp/human-fly/tmp") as directory:
            root = Path(directory)
            episode = root / "seed-200"
            episode.mkdir()
            (episode / "metrics.json").write_text(json.dumps(
                {"mode": "teacher_query", "label_controller": "teacher", "kinematic_play": False, "seed": 200}))
            np.savez(episode / "traces.npz", policy_observation=observation[None],
                     expert_action=target[None], policy_action=applied[None])
            x, labels, _ = load_demonstrations(root)
            np.testing.assert_array_equal(labels.numpy()[0], target)
            np.testing.assert_array_equal(x.numpy()[0], observation)

    def test_resumed_updates_match_uninterrupted(self):
        # Exercise real data loading, optimizer serialization and sampling RNG.
        with tempfile.TemporaryDirectory(dir="/home/mark/tmp/human-fly/tmp") as directory:
            root = Path(directory)
            rng = np.random.default_rng(11)
            for split, seed in (("train", 10), ("validation", 100)):
                episode = root / split / f"seed-{seed}"
                episode.mkdir(parents=True)
                (episode / "metrics.json").write_text(json.dumps(
                    {"mode": "teacher", "kinematic_play": False, "seed": seed}))
                np.savez(episode / "traces.npz",
                         policy_observation=rng.normal(size=(12, 748)).astype("float32"),
                         policy_action=np.tanh(rng.normal(size=(12, 100))).astype("float32"))
            common = dict(kind="mlp", seed=3, batch=4, report_every=3,
                          learning_rate=None, train_data=root / "train",
                          validation_data=root / "validation")
            with redirect_stdout(io.StringIO()):
                train(argparse.Namespace(**common, steps=6, resume=None, output=root / "whole"))
                train(argparse.Namespace(**common, steps=3, resume=None, output=root / "part"))
                train(argparse.Namespace(**common, steps=6,
                                         resume=root / "part/checkpoint-000003.pt",
                                         output=root / "resumed"))
            whole = torch.load(root / "whole/checkpoint-000006.pt", weights_only=True)
            resumed = torch.load(root / "resumed/checkpoint-000006.pt", weights_only=True)
            for name, value in whole["state_dict"].items():
                self.assertTrue(torch.equal(value, resumed["state_dict"][name]), name)
            self.assertTrue(torch.equal(whole["sampling_rng"], resumed["sampling_rng"]))


if __name__ == "__main__":
    unittest.main()
