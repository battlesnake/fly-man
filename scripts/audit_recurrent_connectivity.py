"""Saved-graph reachability/cycle audit; no actor, physics or optimizer."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order, connected_components


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def reach(matrix, roots):
    n=matrix.shape[0]
    tail=sparse.csr_matrix((np.ones(len(roots),np.float32),(np.zeros(len(roots),int),roots)),shape=(1,n))
    augmented=sparse.bmat([[matrix,None],[tail,sparse.csr_matrix((1,1))]],format='csr')
    # bmat's None cannot establish an extra column for a known nonempty block.
    assert augmented.shape==(n+1,n+1)
    order,parents=breadth_first_order(augmented,n,directed=True,return_predecessors=True)
    depth=np.full(n+1,-1,np.int32);depth[n]=-1
    for node in order[1:]:depth[node]=depth[parents[node]]+1
    return depth[:n]


def main():
    started=time.monotonic()
    root=Path('artifacts/verification/full-recurrent-mobility-20261107')
    output=root/'connectivity-audit.json'
    if output.exists():raise ValueError('Saved graph audit already exists; never overwrite')
    graph=Path('/home/mark/tmp/human-fly/processed/flywire-v783/incoming_l2.npz')
    expected='4dc29a5d431a5fac466487cbe4988eba835602dedb9f955dce8b916e4f4adb83'
    if sha(graph)!=expected:raise ValueError('Graph changed')
    full=json.loads((root/'full/report.json').read_text())
    if not full['passed']:raise ValueError('Full core qualification incomplete')
    config=full['config']['core']
    m=sparse.load_npz(graph)
    m.data=np.ones(m.nnz,np.float32)  # Topology only; signs stay in the actor.
    forward=reach(m.T.tocsr(),config['inputs'])
    backward=reach(m,config['outputs'])
    both=(forward>=0)&(backward>=0)
    count,labels=connected_components(m,directed=True,connection='strong')
    sizes=np.bincount(labels)
    post=np.repeat(np.arange(m.shape[0],dtype=np.int32),np.diff(m.indptr))
    cyclic_edges=(labels[post]==labels[m.indices])&(sizes[labels[post]]>1)
    report=dict(passed=True,graph_sha256=expected,source_sha256=sha(__file__),
        full_report_sha256=sha(root/'full/report.json'),nodes=m.shape[0],edges=m.nnz,
        input_reachable_nodes=int((forward>=0).sum()),readout_ancestor_nodes=int((backward>=0).sum()),
        nodes_on_possible_input_readout_paths=int(both.sum()),
        edges_on_possible_input_readout_paths=int((both[post]&both[m.indices]).sum()),
        strongly_connected_components=int(count),largest_strong_component=int(sizes.max()),
        nodes_in_multi_neuron_cycles=int((sizes[labels]>1).sum()),edges_inside_cyclic_components=int(cyclic_edges.sum()),
        shortest_input_to_readout_hops=forward[config['outputs']].tolist(),
        interpretation='Structural possibilities, not measured influence, learned memory or physical stability.',
        physics=0,inference=0,optimizer=0,elapsed_seconds=time.monotonic()-started)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='shortest_input_to_readout_hops'}),flush=True)


if __name__=='__main__':main()
