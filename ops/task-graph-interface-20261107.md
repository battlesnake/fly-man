# Stochastic graph interface check

Separate CPU-only engineering after the native recorder qualification. No native
rollouts, teacher calls, optimizer or production actor. New files preserve the
previous CommonStudent and graph sources. Both pre-tanh mean and log standard
deviation come from graph readout, with 138 independent samples and density terms
before exact expansion to700 muscles. Use a stable tanh Jacobian, no inverse tanh
of old actions, extra squash, direct observation bypass or copied-muscle entropy.

Six fixture tests check the density against PyTorch's transformed Normal,
saturated finite gradients, exact mapping/single squash, both heads' graph
dependency, explicit RNG restoration and changed configuration/buffer refusal.
Then `scripts.qualify_task_graph_actor` uses the actual fixed graph, shared
training-only normalization and four saved fitting observations, with fresh seed
71107001. Initial log std -2, bounds[-5,1], existing1024input/512output/2round
graph. Verify deterministic compatibility, sampling restore, finite backward
gradients, silence intervention, dimensions and fixed source/data hashes. Do not
repeat the earlier full-versus-compiled graph qualification or claim these new
checks qualify SAC optimizers, GPU arithmetic, pacing or physical walking.

Root `artifacts/verification/task-graph-interface-20261107` refuses overwrite.
CPU4GiB, one Torch/BLAS thread, CUDA hidden,180worker/210AIRA/600total including
queue; scratch `/home/mark/tmp/human-fly/task-graph-interface-20261107`. Preserve
any partial/failure and exact costs. No checkpoint is produced for production.
Inspect actual tests/report/normal exit and hashes, not just queue admission.
All prior campaigns, pins and final tests remain unchanged.
