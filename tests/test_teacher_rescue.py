import unittest
from human_fly.teacher_rescue import InstabilityTrigger


class TeacherRescueTests(unittest.TestCase):
    def test_takeover_requires_causal_sustained_instability_and_latches(self):
        trigger=InstabilityTrigger(.02,earliest=.6,dwell=.12)
        for i in range(30): self.assertFalse(trigger.observe(i*.02,False))
        for i in range(30,36): self.assertFalse(trigger.observe(i*.02,False))
        self.assertTrue(trigger.observe(.72,False))
        self.assertAlmostEqual(trigger.time,.72)
        self.assertTrue(trigger.observe(.74,True));self.assertAlmostEqual(trigger.time,.72)

    def test_stable_interval_resets_the_dwell(self):
        trigger=InstabilityTrigger(.02,earliest=0,dwell=.06)
        self.assertFalse(trigger.observe(0,False));self.assertFalse(trigger.observe(.02,False))
        self.assertFalse(trigger.observe(.04,True))
        self.assertFalse(trigger.observe(.06,False));self.assertFalse(trigger.observe(.08,False))
        self.assertFalse(trigger.observe(.10,False))
        self.assertTrue(trigger.observe(.12,False))
