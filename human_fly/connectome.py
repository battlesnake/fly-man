"""Validate the distributed FlyWire tables and build an incoming sparse operator."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from human_fly.runtime import ROOT


SOURCE = Path("/home/mark/tmp/human-fly/sources/flywire-v783")
PROCESSED = Path("/home/mark/tmp/human-fly/processed/flywire-v783")
COLUMNS = ["Presynaptic_ID", "Postsynaptic_ID", "Presynaptic_Index", "Postsynaptic_Index",
           "Connectivity", "Excitatory", "Excitatory x Connectivity"]


def incoming_matrix(pre, post, weight, neurons):
    """A[post, pre] means A @ activity propagates presynaptic to postsynaptic."""
    matrix = sparse.coo_matrix((np.asarray(weight, dtype=np.float32), (post, pre)),
                               shape=(neurons, neurons)).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def normalize_incoming(matrix):
    """Engineering normalization, distinct from biological synapse strength."""
    result = matrix.copy()
    norm = np.sqrt(np.asarray(result.power(2).sum(axis=1)).ravel())
    inverse = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    result.data *= np.repeat(inverse, np.diff(result.indptr))
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_and_build(source=SOURCE, output=PROCESSED):
    started = time.perf_counter()
    manifest = json.loads((source / "manifest.json").read_text())
    pins = json.loads((ROOT / "configs/connectome-assets.json").read_text())
    if manifest["commit"] != pins["commit"]:
        raise ValueError("Connectome manifest revision mismatch")
    for name, pin in pins["files"].items():
        record = manifest["files"][name]
        if record["git_blob_sha1"] != pin["git_blob_sha1"] or digest(source / name) != record["sha256"]:
            raise ValueError(f"Connectome source changed: {name}")
    with (source / "Completeness_783.csv").open() as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != ["", "Completed"]:
            raise ValueError(f"Unexpected neuron-table header: {header}")
        rows = list(reader)
    ids = np.asarray([int(row[0]) for row in rows], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate neuron IDs")
    import pyarrow.parquet as pq
    table = pq.ParquetFile(source / "Connectivity_783.parquet")
    n = table.metadata.num_rows
    pre = np.empty(n, dtype=np.int32)
    post = np.empty(n, dtype=np.int32)
    weights = np.empty(n, dtype=np.float32)
    offset = 0
    signs = {}
    synapses = 0
    max_count = 0
    for batch in table.iter_batches(batch_size=131072, columns=COLUMNS):
        if any(column.null_count for column in batch.columns):
            raise ValueError("Null values in required edge columns")
        arrays = {name: batch.column(i).to_numpy() for i, name in enumerate(COLUMNS)}
        src, dst = arrays["Presynaptic_Index"], arrays["Postsynaptic_Index"]
        if np.any(src < 0) or np.any(dst < 0) or np.any(src >= len(ids)) or np.any(dst >= len(ids)):
            raise ValueError("Edge endpoint outside neuron table")
        if not np.array_equal(ids[src], arrays["Presynaptic_ID"]) or not np.array_equal(ids[dst], arrays["Postsynaptic_ID"]):
            raise ValueError("Neuron ID/index mapping mismatch")
        counts, sign = arrays["Connectivity"], arrays["Excitatory"]
        signed = arrays["Excitatory x Connectivity"]
        if np.any(counts <= 0) or not np.isin(sign, [-1, 0, 1]).all():
            raise ValueError("Invalid synapse count or sign")
        if not np.array_equal(counts * sign, signed):
            raise ValueError("Signed weights disagree with source counts/signs")
        end = offset + batch.num_rows
        pre[offset:end], post[offset:end], weights[offset:end] = src, dst, signed
        offset = end
        synapses += int(counts.sum())
        max_count = max(max_count, int(counts.max()))
        for value, count in zip(*np.unique(sign, return_counts=True)):
            signs[str(int(value))] = signs.get(str(int(value)), 0) + int(count)
    if offset != n or max_count > 2**24:
        raise ValueError("Row count mismatch or float32 cannot exactly represent a source weight")
    matrix = incoming_matrix(pre, post, weights, len(ids))
    normalized = normalize_incoming(matrix)
    output.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(output / "signed_counts.npz", matrix)
    sparse.save_npz(output / "incoming_l2.npz", normalized)
    np.save(output / "neuron_ids.npy", ids)
    report = {
        "source_manifest": manifest, "neurons": len(ids), "source_edge_rows": n,
        "source_synapse_count_sum": synapses, "nonzero_aggregated_edges": matrix.nnz,
        "edge_sign_counts": signs, "max_synapses_per_source_edge": max_count,
        "completed_true_rows": sum(row[1] == "True" for row in rows),
        "zero_incoming_neurons": int(np.sum(np.diff(matrix.indptr) == 0)),
        "self_edges": int(np.count_nonzero(matrix.diagonal())),
        "matrix_orientation": "row=postsynaptic, column=presynaptic; incoming = A @ activity",
        "normalization": "L2 norm of each incoming row; engineering choice, not original LIF dynamics",
        "all_endpoint_ID_index_joins_verified": True,
        "all_signed_weight_products_verified": True,
        "raw_csr_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
        "processing_seconds": time.perf_counter() - started,
        "processed_files": {name: {"sha256": digest(output / name), "bytes": (output / name).stat().st_size}
                            for name in ("signed_counts.npz", "incoming_l2.npz", "neuron_ids.npy")},
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    local = ROOT / "artifacts/connectome"
    local.mkdir(parents=True, exist_ok=True)
    (local / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("source_manifest", "processed_files")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=PROCESSED)
    args = parser.parse_args()
    validate_and_build(args.source, args.output)
