import unittest

import numpy as np

from human_fly.connectome import incoming_matrix, normalize_incoming


class ConnectomeTests(unittest.TestCase):
    def test_direction_and_signed_aggregation(self):
        # Two 0 -> 1 entries add; 1 -> 2 inhibits; node 3 is disconnected.
        matrix = incoming_matrix([0, 0, 1], [1, 1, 2], [2, 3, -4], 4)
        np.testing.assert_array_equal(matrix @ [7, 11, 13, 17], [0, 35, -44, 0])

    def test_normalization_preserves_direction_signs_and_empty_rows(self):
        matrix = incoming_matrix([0, 1], [2, 2], [3, -4], 4)
        normalized = normalize_incoming(matrix)
        np.testing.assert_allclose(normalized.toarray()[2], [.6, -.8, 0, 0])
        self.assertTrue(np.isfinite(normalized.data).all())
        self.assertEqual(matrix[2, 0], 3)


if __name__ == "__main__":
    unittest.main()
