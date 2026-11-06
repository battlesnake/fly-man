# Shared student CUDA qualification — engineering only

The predictor series remains stopped. This checks the common fitting method for
fresh MLP, GRU and graph controls, not a production endpoint or walking skill.
Prerequisites are the admitted common-bank pilot, its completed data audit,
shared 16k-row normalization, five interface tests and three sequence-fit tests.
No teacher collection, old failed CUDA fit or completed audit is repeated.

One shared learner uses Adam 3e-5, foreach disabled, clip norm 1, four windows
per update, up to 32 past context plus 32 supervised frames, right padding only.
Uniform admitted episode/start sampling uses its own CPU generator. Context and
padding receive no direct loss. All models receive the same sampled inputs and
targets. The loss is action MSE plus actual sigmoid-excitation MSE, weighted
equally between the first 100 leg muscles and 600 upper-body muscles. GRU state
resets per window; evaluation carries it through each episode. This engineering
fixture contains four 64-frame training snippets, not validation data.

scripts.qualify_common_students checks full real-graph sparse/dense CPU output
(max 2e-6) and parameter gradients (atol 2e-5, rtol 1e-3), CUDA outputs (max 1e-4)
and gradients at the same tolerances, then 4+4 actual updates versus restoring
4 and repeating the next 4. Full optimizer, model, sampling/global RNG and
counters must match EXACTLY; differences record tensor path/count/magnitude.
Twelve actual updates per model, 36 total; all weights excluded from production.
Pinned CPU-only-wheel sparse inference of each trained engineering snapshot must
also match CUDA actions and GRU hidden state within 1e-4. Changed normalization
must be refused. Record total/effective parameters, compiled operator sizes,
actual time, target-frame count, allocator and externally monitored total VRAM.

Only the two compiled graph operators are dense on GPU; full adjacency remains
sparse. Fixed wiring content is part of the model config/checkpoint identity.
The old unlocalized CUDA continuation failure is preserved and has no inferred
cause. Do not lower equality requirements or reuse its weights.

Pinned Torch 2.10.0+cu128, CUDA12.8; CUBLAS_WORKSPACE_CONFIG=:4096:8 is set before
CUDA initialization, deterministic algorithms on, TF32 and cuDNN benchmarking
off. General reproducibility settings do not replace the actual continuation
check. See [PyTorch 2.10 deterministic algorithms](https://docs.pytorch.org/docs/2.10/generated/torch.use_deterministic_algorithms.html).

Night-only initial execution: --gpu UNPACED, 3GB allocator, whole-device watchdog
7GB/absolute project8GB, 6GiB host and 4GiB VRAM reservation; runtime480/outer510/
AIRA540s. Run only after the current CPU collection segment releases the existing
global runtime lock. Do not change active collector sources or launch a competing
runtime. No daytime qualification is claimed. Any failure retains its report and
engineering snapshots; a fresh correction must be identified separately.

After success, declare matched fixed production doses/seeds/endpoints using the
measured cost before training. The 160k-row packing helper streams earliest
admitted episodes per stratum into disk arrays, independent of validation.
Larger doses remain nested. No production endpoint is declared by this check.
