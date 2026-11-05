# Next hypothesis if input-only recovery learning remains limited

The measured input-to-command Jacobians have all 138 local output directions,
but singular-value ratios of 22,411–56,176. The supervised input fit lowered
held-out labels modestly and improved some back shoves, while all lateral jabs
still fail. This suggests testing where adaptation occurs, without claiming that
conditioning has been proved to cause the physical failures.

A clean independent comparison would retain the original 300k body encoder,
signed graph, node parameters and readout. Add a zero-initialized, bias-free
512→138 readout adapter on the **graph's normalized output features**, multiplied
by the same causal actual-load trace used by the qualified input branch:

`command = tanh(original_readout(graph_features) + load_trace * delta_readout(graph_features))`

At zero load trace the original controller remains exactly unchanged, including
its known calm failure. With load, corrections depend on features already passed
through the fly graph; there is no parallel body-observation-to-muscle policy or
teacher takeover. This changes the learned interface, not the connectome wiring.
The adapter has 70,656 weights. Its per-command parameter Jacobian avoids the
additional upstream signal attenuation, but saturation and limited state coverage
may still prevent useful recovery. Native physical tests must decide.

Prefer an explicit new actor feature version carrying the single measured trace
alongside the original 3,601 body observations. Do not reconstruct a hidden gate
from unrelated feature magnitudes or silently reinterpret existing checkpoints.
Use independent fresh conversion from original 300k for a fair interface test;
preserve the promising 4,096-update input fit separately. Require zero-conversion
parity, exact arbitrary-adapter zero-cue actions across batch sizes, nonzero-cue
checkpoint reload, native recorder/inference parity, and unchanged frozen weights.
Unsupported learning paths must fail explicitly until qualified.

Only after the active PPO outcome and this qualification, declare a fixed
teacher-supervised endpoint on the same four fitting starts / three label-check
starts before running it. Keep original recovery gates and compare any promising
result with the already qualified input fit as well as 300k. Do not pick an
intermediate fit or weaken the meaning of recovery to get a pass.

Implementation and the fixed supervised protocol are now prepared in
[the endpoint specification](gated-readout-supervised-20261102.md). Native and
optimizer qualification must pass before fitting; read progress for actual
completion rather than treating this specification as a result. Its zero-cue guarantee
also highlights a limitation shared with the existing force-cued controller:
internally developing imbalance without external load cannot be repaired while
requiring identical calm trajectories. Ultimately a separately verified,
state-triggered recovery path is needed for that limitation; constant artificial
wind is not evidence that it has been solved.
