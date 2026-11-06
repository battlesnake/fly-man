import unittest
import numpy as np
from scipy import sparse
from human_fly.wiring_controls import degree_preserving, random_sparse, signed_degrees, interface_report, RewiringExhausted


class WiringControls(unittest.TestCase):
    def setUp(self):
        n = 18
        row = np.repeat(np.arange(n), 3)
        col = np.asarray([[(i+1)%n, (i+4)%n, (i+7)%n] for i in range(n)]).ravel()
        self.matrix = sparse.csr_matrix((np.tile([.25, -.5, .75], n), (row, col)), shape=(n,n))
        self.matrix[0,0] = .125
        self.matrix.sort_indices()

    def test_swap_keeps_signed_degrees_row_weights_diagonal_and_input(self):
        before = self.matrix.copy()
        result, report = degree_preserving(self.matrix, seed=61106610, swaps=100, max_attempts=5000)
        self.assertTrue(report['completed']); self.assertEqual(report['accepted_swaps'],100)
        self.assertLess(report['retained_edge_fraction'], .9)
        self.assertEqual((self.matrix != before).nnz,0)
        np.testing.assert_array_equal(result.diagonal(),before.diagonal())
        for sign, degree in signed_degrees(before).items():
            for direction, values in degree.items():
                np.testing.assert_array_equal(values,signed_degrees(result)[sign][direction])
        for i in range(len(before.indptr)-1):
            np.testing.assert_array_equal(np.sort(result[i].data),np.sort(before[i].data))
        self.assertTrue(result.has_canonical_format);self.assertEqual(result.nnz,before.nnz)

    def test_repeatability_local_rng_and_zero_swap_identity(self):
        np.random.seed(17);state=np.random.get_state()
        a, ra=degree_preserving(self.matrix,seed=9,swaps=20,max_attempts=1000)
        b, rb=degree_preserving(self.matrix,seed=9,swaps=20,max_attempts=1000)
        self.assertEqual((a!=b).nnz,0);self.assertEqual(ra,rb)
        for x,y in zip(state,np.random.get_state()):np.testing.assert_array_equal(x,y)
        z,_=degree_preserving(self.matrix,seed=9,swaps=0,max_attempts=0)
        self.assertEqual((z!=self.matrix).nnz,0)

    def test_impossible_swaps_fail_with_counts(self):
        dense=sparse.csr_matrix(np.ones((4,4),dtype=np.float32))
        with self.assertRaises(RewiringExhausted) as caught:
            degree_preserving(dense,seed=1,swaps=1,max_attempts=10)
        self.assertEqual(caught.exception.report['attempts'],10)
        self.assertEqual(caught.exception.report['accepted_swaps'],0)
        self.assertFalse(caught.exception.report['completed'])

    def test_random_sparse_has_unique_coordinates_and_global_weight_identity(self):
        result, report=random_sparse(self.matrix,seed=12)
        again,_=random_sparse(self.matrix,seed=12)
        self.assertEqual((result!=again).nnz,0);self.assertEqual(result.nnz,self.matrix.nnz)
        self.assertTrue(result.has_canonical_format)
        np.testing.assert_array_equal(result.diagonal(),self.matrix.diagonal())
        np.testing.assert_array_equal(np.sort(result.data),np.sort(self.matrix.data))
        self.assertFalse(report['preserves_signed_degrees'])

    def test_fixed_interface_reports_disconnected_readout_without_resampling(self):
        graph=sparse.csr_matrix((np.array([1.,-1.,1.]),([1,2,4],[0,1,3])),shape=(6,6))
        report=interface_report(graph,[0],[2,5])
        self.assertEqual(report['reachable_outputs'],1)
        self.assertEqual(report['unreachable_output_nodes'],[5])
        self.assertEqual(report['compiled'],[dict(rows=1,columns=1,edges=1),dict(rows=2,columns=1,edges=1)])
        self.assertEqual(report['effective_gain_bias_neurons'],3)
        self.assertFalse(report['interfaces_resampled'])
        with self.assertRaises(ValueError):interface_report(graph,[0],[0])

    def test_bad_graphs_or_unbounded_requests_are_refused(self):
        for bad in (sparse.csr_matrix([[0.,np.nan],[1.,0.]]),sparse.csr_matrix(np.ones((2,3))),sparse.csr_matrix([[0,1],[1,0]])):
            with self.assertRaises(ValueError):degree_preserving(bad,seed=1,swaps=1,max_attempts=10)
        with self.assertRaises(ValueError):degree_preserving(self.matrix,seed=1,swaps=10,max_attempts=9)


if __name__=='__main__':unittest.main()
