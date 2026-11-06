# Matched fresh student campaign — preparation, no learner launched

Use the common raw sequence bank, identical muscle grouping and normalization for
all architectures. No inherited walking checkpoint is loaded. Fresh MLP, GRU and
stateless graph are the first comparison; null wiring and a recurrent graph follow.
Non-graph actors are research controls, not replacements for the main graph motor
path. No existing rejected actor/engineering weight may initialize a production fit.

Implemented common_students.py interfaces: 2304 raw fields, current physical
state plus commands; mean/variance for 2289 physical fields and unchanged 15
commands. Normalize using only the first 16 admitted pilot episodes per stratum
(16,000 rows), variance floor 1e-4 and clip 10, unchanged across larger data doses.
Keep this explicit: fresh normalization changes from the historical setup; only
the NEW matched comparisons isolate architecture/data effects.

MLP: 1024/256 hidden widths. GRU: 512 input encoding and 512 recurrent units,
episode-reset hidden state. Graph: existing sampled 1024/512 I/O, signed wiring,
two stateless rounds, learned encoder/decoder/neuron gains/biases. Graph interface
seed stays fixed; parameter initialization seeds will vary. All architectures
emit 138 group commands expanded exactly to 700 muscles. Report actual total and
effective parameter counts, including unused graph neuron parameters. No teacher
phase, reference, elapsed time, planned force or teacher latent state is input.

Prospective training windows have up to 32 past context frames and 32 supervised
frames, right-padded within one episode. No concatenation across episodes; reset
GRU state per window and carry it during each physical evaluation. Mask context,
padding and failed data. Context remains within truncated backpropagation; no
future frames affect earlier predictions. All models use identical windows and
target frames. Predeclare seeds/doses/fixed optimizer endpoints after measuring
the common execution path; those full learner parameters are NOT yet launched.
Teacher losses end in any later task-only stage. Student-visited DAgger data is
still required separately; expert-only coverage is not that result.

## CPU/GPU engineering

Five focused interface tests cover sequence/stream/reset equivalence and causality,
grouped outputs, isolated initialization RNG, graph-only transmission and
localized tensor mismatch reports. A dense version of the two COMPILED graph
operators is an execution candidate for GPU continuation, not a changed wiring
or an attempt to make the full 138k-neuron adjacency dense. It must pass actual
full-graph output/gradient and CPU/CUDA parity checks before use. Existing sparse
CPU inference remains the intended native evaluator. Dense arithmetic is not
admitted merely by the toy unit test or because it might avoid sparse reductions.

The older CUDA fit's actual 24-update continuation failure was a blank tensor
assertion, not a proved sparse-kernel cause. The new tensor_differences helper
records exact paths, unequal counts and maximum errors. No tolerance is silently
relaxed. Save actual optimizer/RNG/counter restoration, current-state action
parity, parameter/graph identity, peak memory and throughput in one batched
qualification. All engineering optimizer weights are discarded.

PyTorch warns that deterministic-algorithm mode alone does not guarantee full
application reproducibility; RNN/CUDA settings also matter. Check the pinned
2.10/cu128 runtime, set a documented cuBLAS workspace configuration before CUDA,
disable TF32 for parity and preserve all failures. References:
[deterministic algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)
and [RNN determinism](https://docs.pytorch.org/docs/stable/cudnn_rnn_determinism.html).
These general documents do not diagnose the historical failure.

Use unpaced --gpu overnight, verified aggregate monitoring <8 GB and an allocator
budget below 6 GB (aim total <7 GB). Daytime still requires the qualified 5/10 ms
synchronized path; new code is not admitted for daytime CUDA without testing it.
GPU jobs remain separate from the active CPU collection. No GPU qualification or
production fit has run for these new classes at declaration. Physical evaluations
use 100+ paired cases per condition and multiple training seeds with uncertainty
and time-to-fall; old eight-case gate decisions stay preserved.

## Shared fitting implementation (not a launched production endpoint)

common_fit.py now supplies uniform episode/start sampling, four right-padded
windows per update, up to 32 context/32 target frames, equal leg/upper-body
weighted action-plus-excitation loss, Adam3e-5 with foreach disabled and gradient
clip1. The three CPU tests cover boundaries/masks, real optimizer/RNG continuation
and changed-data/normalization refusal. Their result and the full GPU qualification
must be read before launch; implementation alone is not qualification.

The data packer selects the first16/160/1600 admitted episodes per stratum from
a contiguous completed prefix (16k/160k/1.6M rows). It streams verified raw arrays
into memory maps, records every source shard, checks exact roundtrip and hashes
large files in chunks. It does not recompute normalization at larger doses or
use validation to select examples. Original failed episodes remain evidence.
The first two doses can be prepared while collection continues; this is not new
physics. train_common_student.py is a prepared, night-only generic runner that
requires an explicit sealed campaign specification and passed qualification.
No such production specification or endpoint has been launched at this entry.

For physical comparisons, source archives40–49 remain outside all fitting data.
A prospective matrix can pair ten starts per source with common force schedules,
100 cases per condition and all training seeds. These are100 paired cases from
TEN source trajectories, not100 independent source trajectories; uncertainty
must cluster by source and report the training-seed variation. Preserve failures,
full tails, invalids and time-to-fall/progress distributions. Six-second screens
cannot establish long-term stability: use a separately declared longer follow-up
and avoid promoting a motor controller from a tiny count difference. New unseen
source starts and student-state DAgger remain required rather than treating
repeated windows from expert walking as independent recovery demonstrations.
