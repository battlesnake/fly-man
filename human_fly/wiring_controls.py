"""Offline null-wiring construction. No actor, optimizer or simulator calls.

All matrices use A[postsynaptic, presynaptic]. These controls do not establish
uniform random graph sampling, mixing, trainability or anatomical benefit.
"""
import numpy as np
from scipy import sparse


class RewiringExhausted(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__('Bounded rewiring did not reach its declared swap count')


def checked(matrix):
    if not sparse.isspmatrix_csr(matrix) or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError('Require a square CSR graph with at least two neurons')
    if not matrix.has_canonical_format or not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError('Require sorted, unique floating-point edges')
    if not np.isfinite(matrix.data).all() or np.any(matrix.data == 0):
        raise ValueError('Require finite nonzero edges')
    return matrix.copy()


def signed_degrees(matrix):
    """Separate positive/negative incoming and outgoing edge counts per neuron."""
    matrix = checked(matrix)
    row = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    return {label: dict(incoming=np.bincount(row[mask], minlength=matrix.shape[0]),
                        outgoing=np.bincount(matrix.indices[mask], minlength=matrix.shape[0]))
            for label, mask in (('positive', matrix.data > 0), ('negative', matrix.data < 0))}


def degree_preserving(matrix, *, seed, swaps, max_attempts):
    """Swap sources of same-sign edges, preserving each target's weight multiset.

    Diagonal edges are frozen. Parallel edges and new self edges are refused.
    Per-neuron signed in/out degrees are exact. Outgoing weight sums can change.
    The accepted-swap count is a bounded construction, not a mixing guarantee.
    Failure exposes counts but never returns a partially rewired candidate.
    """
    original = checked(matrix)
    if not isinstance(swaps, int) or not isinstance(max_attempts, int) or swaps < 0 or max_attempts < swaps:
        raise ValueError('Require bounded nonnegative integer swap and attempt counts')
    n = original.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(original.indptr))
    columns = original.indices.astype(np.int64, copy=True)
    weights = original.data.copy()
    movable = np.flatnonzero(rows != columns)
    occupancy = set((rows*n + columns).tolist())
    rng = np.random.default_rng(seed)
    accepted = attempts = 0
    while accepted < swaps and attempts < max_attempts and len(movable) >= 2:
        attempts += 1
        i, j = movable[rng.integers(len(movable), size=2)]
        r, s, u, v = int(rows[i]), int(rows[j]), int(columns[i]), int(columns[j])
        if r == s or u == v or (weights[i] > 0) != (weights[j] > 0):
            continue
        if r == v or s == u or r*n+v in occupancy or s*n+u in occupancy:
            continue
        occupancy.remove(r*n+u); occupancy.remove(s*n+v)
        occupancy.add(r*n+v); occupancy.add(s*n+u)
        columns[i], columns[j] = v, u
        accepted += 1
    report = dict(kind='signed-degree-swap-v1', seed=int(seed), requested_swaps=swaps,
                  accepted_swaps=accepted, attempts=attempts, max_attempts=max_attempts,
                  movable_edges=len(movable), completed=accepted == swaps,
                  fixed_self_edges=int(np.count_nonzero(original.diagonal())),
                  preserves_incoming_weight_multisets=True, preserves_signed_degrees=True,
                  preserves_outgoing_weight_sums=False, uniform_sampling_claim=False)
    if not report['completed']:
        raise RewiringExhausted(report)
    result = sparse.csr_matrix((weights, columns, original.indptr.copy()), shape=original.shape)
    result.sort_indices()
    old_codes = rows*n + original.indices
    report['retained_edge_fraction'] = float(np.isin(old_codes, np.fromiter(occupancy, dtype=np.int64)).mean()) if len(old_codes) else 1.
    return result, report


def random_sparse(matrix, *, seed):
    """Same size, edge count and global signed weights; diagonal held fixed.

    Off-diagonal coordinates are sampled without replacement. Degrees and
    per-neuron weight/sign statistics deliberately are not preserved. The usual
    incoming L2 normalization must be applied afterwards by the preparation job.
    """
    original = checked(matrix)
    n = original.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(original.indptr))
    diagonal = rows == original.indices
    count = int(np.count_nonzero(~diagonal))
    rng = np.random.default_rng(seed)
    codes = rng.choice(n*(n-1), count, replace=False)
    new_rows, new_columns = codes//(n-1), codes % (n-1)
    new_columns += new_columns >= new_rows
    weights = original.data[~diagonal][rng.permutation(count)]
    result = sparse.coo_matrix((np.concatenate((weights, original.data[diagonal])),
        (np.concatenate((new_rows, rows[diagonal])),
         np.concatenate((new_columns, original.indices[diagonal])))), shape=original.shape).tocsr()
    return result, dict(kind='same-size-random-sparse-v1', seed=int(seed), completed=True,
                        edges=int(result.nnz), fixed_self_edges=int(diagonal.sum()),
                        preserves_signed_degrees=False, preserves_global_weights=True)


def interface_report(matrix, input_nodes, output_nodes):
    """Audit FIXED interfaces and two-round compiled authority without an actor."""
    matrix = checked(matrix)
    arrays = []
    for values in (input_nodes, output_nodes):
        values = np.asarray(values)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer) or not len(values):
            raise ValueError('Require explicit nonempty integer interfaces')
        if len(np.unique(values)) != len(values) or np.any(values < 0) or np.any(values >= matrix.shape[0]):
            raise ValueError('Invalid interface indices')
        arrays.append(values)
    inputs, outputs = arrays
    if np.intersect1d(inputs, outputs).size:
        raise ValueError('Input and output interfaces must stay disjoint')
    binary = matrix.copy(); binary.data = np.ones(matrix.nnz, np.float64)
    reached = np.zeros(matrix.shape[0]); reached[inputs] = 1
    for _ in range(2):
        reached = (binary @ reached > 0).astype(np.float64)
    middle = np.unique(matrix[outputs].indices)
    operators = (matrix[middle][:, inputs], matrix[outputs][:, middle])
    return dict(inputs=len(inputs), outputs=len(outputs),
                reachable_outputs=int(np.count_nonzero(reached[outputs])),
                unreachable_output_nodes=outputs[reached[outputs] == 0].tolist(),
                effective_gain_bias_neurons=len(np.union1d(middle, outputs)),
                compiled=[dict(rows=x.shape[0], columns=x.shape[1], edges=int(x.nnz)) for x in operators],
                interfaces_resampled=False)
