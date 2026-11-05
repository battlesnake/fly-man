import unittest
from human_fly.training_collapse import training_collapse


class TrainingCollapseTests(unittest.TestCase):
    def test_requires_both_low_height_and_tilt(self):
        for height,upright in ((.35,.1),(.34,.5),(.2,.9),(.9,.1)):
            self.assertIsNone(training_collapse({'pelvis_height':height,'upright_cosine':upright}))
        for height,upright in ((.34,.49),(.154,.088),(.149,-.063)):
            self.assertIsNotNone(training_collapse({'pelvis_height':height,'upright_cosine':upright}))

    def test_invalid_measurement_is_not_a_valid_terminal(self):
        for bad in (float('nan'),float('inf'),-float('inf')):
            for state in ({'pelvis_height':bad,'upright_cosine':0.},
                          {'pelvis_height':.2,'upright_cosine':bad}):
                with self.assertRaises(ValueError):training_collapse(state)


if __name__=='__main__':unittest.main()
