# First connectome-control pilot

This is an engineering experiment begun on **2026-10-29**, after reproducing the
human teacher. It is not a reproduction of FlyGM or a biological brain emulation.
Training results will be recorded in [progress](progress.md).

## Data and checks

Use the v783 tables distributed with the
[Shiu brain model](https://github.com/philshiu/Drosophila_brain_model), pinned to
`91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`. The local files contain:

- **138,639 neurons**, all marked completed in the supplied table.
- **15,091,983 directed weighted edges**, representing 54,492,922 source synapses.
- 9,059,302 positive and 6,032,681 negative weighted edges.
- No self-edges; 1,549 neurons have no incoming edge in this distributed set.

These are measured counts for this package, distinct from headline reconstruction
counts in the research review. No neuron-class annotation has been inferred from
the completion flag.

Every edge's presynaptic/postsynaptic index was checked against its full integer
FlyWire ID. Every signed weight was checked against the source connectivity count
and sign. The sparse matrix uses **row = postsynaptic, column = presynaptic**, so
`A @ activity` propagates activity in the intended direction. Small analytical
tests independently check direction, inhibition, and duplicate-edge aggregation.

The raw float32/int32 CSR representation occupies **121,290,424 bytes**, excluding
framework state and activations. Construction/validation took about 17.7 seconds
and AIRA observed about 843 MB peak RAM. Source hashes and processed-file hashes
are saved with the derived data.

## Model being tested

1. Normalize the teacher's 748 body/reference observations using its frozen
   statistics.
2. A learned linear map and tanh inject activity into 1,024 selected neurons.
3. Propagate twice across the full supplied graph. Each incoming row is normalized
   by its L2 norm. Apply a learned positive gain and bias per neuron, then tanh.
4. Read 512 selected output neurons, apply fixed layer normalization, and use a
   small linear/tanh decoder to produce 100 muscle-policy commands.
5. Apply the original muscle activation mapping and step MS-Human physics.

The interface neurons are reproducibly sampled, with outputs reachable from the
inputs and disjoint from them. **They are engineering interfaces, not annotated
fly sensory or descending neuron populations.** There is no direct observation
skip path to the motor decoder.

The graph and signs are fixed; node gains stay positive. Row normalization,
continuous activity, gains/biases, and mappings to human observations and muscles
are modeling choices. The graph is recomputed from current observations at each
control step, with **no neural state carried between steps**. This avoids pretending
that a feed-forward imitation loop trains recurrent state correctly. Temporal
neural dynamics remain a later experiment.

The fixed sparse transpose is cached for the backward pass. A dense analytical
comparison checks the input gradient. This is an optimization for fixed anatomy;
it does not provide gradients for anatomical edge weights.

## Evaluation before claims

- Benchmark forward and gradient steps at several small batch sizes on CPU.
- Separate teacher training seeds from held-out episode seeds.
- Report action-imitation error and actual closed-loop locomotion separately.
- Keep the reproduced teacher's early-failure cases in the regression suite.
- Test silencing the graph readout to establish whether the graph computation
  affects the resulting actions and movement.
- A conventional MLP imitation baseline can help distinguish general imitation
  problems from graph-specific problems. Its parameter count must be reported;
  it is not automatically a matched architecture control.

Any successful movement would establish this engineered controller's ability to
use fly wiring in this task. It would not establish a biological origin for gait,
visual mistakes, or gestures, nor an advantage over rewired or conventional nets.

## Local artifacts

- Source pins: [connectome-assets.json](../configs/connectome-assets.json).
- Fetcher: [fetch_connectome.py](../scripts/fetch_connectome.py).
- Validation/operator construction: [connectome.py](../human_fly/connectome.py).
- Candidate controller: [graph_policy.py](../human_fly/graph_policy.py).
- Derived data: `/home/mark/tmp/human-fly/processed/flywire-v783`.
- Validation/benchmark reports: `artifacts/connectome/`.

Use the same CPU runtime supervisor and AIRA deadlines as Stage 0. The current
environment includes PyArrow 26.0.0; [requirements-graph.lock](../requirements-graph.lock)
pins the graph experiment dependencies. GPU allocation is not required for the
first benchmark.

## Imitation continuation and corrective data

`human_fly.imitation --resume CHECKPOINT` restores model, optimizer, sampler RNG,
and PyTorch RNG into a new experiment directory. `--steps` is the final cumulative
update count. A test verifies exact equality with uninterrupted updates. Changing
data or batch size is allowed for a documented next training stage; it no longer
represents the same optimization sequence. Parent hashes and current data hashes
are recorded.

The implemented corrective-data route follows the dataset-aggregation idea of
[Ross, Gordon, and Bagnell (2011)](https://proceedings.mlr.press/v15/ross11a.html):
query the expert on states reached by the learner, then train on those labels.
Our collector chooses the teacher or student action per control step using a
seeded Bernoulli draw. It saves **expert labels separately from executed actions**.
Assisted collection episodes are never counted as successful student evaluations.
The teacher is itself fallible; its outputs on unusual states are training targets,
not guaranteed recovery instructions. Pure-student evaluations retain the original
termination threshold and held-out episode seeds.

All current student inputs still contain the teacher's privileged motion references.
Passing this walking test will not establish free navigation or a deployable
reference-free motor skill. Those remain later training gates.

## Dependency compilation (verified for this pilot)

The two-round pilot has a finite dependency region: an input only affects an
output if a path fits within those rounds. The full implementation still evaluates
all 138,639 nodes each round. An alternative execution backend works backwards
from the selected outputs, retaining every required intermediate node and its
learned bias/gain. It keeps the original globally normalized weights; it does not
renormalize the reduced operators. Initial activity outside the input interface
is exactly zero.

This is intended to compute the same controller with fewer operations, including
constant contributions from nodes with no driven input. It is **not** a new
biological circuit selection or a claim that the whole brain influences each
action. The finite dependency region already exists in the full computation.
More propagation rounds or recurrent state would expand it.

Output and gradient comparisons passed on small cyclic graphs with nonzero biases
and the trained real-graph checkpoint. Maximum real-graph action difference was
5.96e-8 and parameter-gradient difference 1.86e-9 on 32 validation observations.
The two operators have 53,662 and 53,665 entries, with 38,389 intermediate nodes.
Measured batch-one CPU inference fell from 25.4 ms to 1.06 ms. See
[progress](progress.md) for timing scope and separate closed-loop results.

The backend can be selected with `--graph-backend compiled` for training and
evaluation. Checkpoints retain the exact interface node indices; construction
uses those indices, and loading rejects a mismatched compiled interface.

## Current walking candidate and coordinate frame

The selected checkpoint is
`artifacts/imitation/graph-continuous-1/checkpoint-100000.pt`. It uses compiled
dependencies and completes 14/20 fresh-seed eleven-second physical walks, against
20/20 for the teacher. The later 120k checkpoint regressed on development data and
was not selected. See [measured experiments](experiment-results.md) for all results,
including failed 35-second graph trials. Training has used imitation and expert
queries only; RL fine-tuning remains unimplemented.

The original teacher receives absolute root coordinates and fails longer-horizon
tests despite completing its three-cycle task. `CycleFrame` subtracts whole-cycle
horizontal translations from current-body, current-reference and future-reference
observation coordinates. It retains one reference cycle and leaves the actual
world pose, motion targets, rewards and physics unchanged. The teacher then
completed 6/6 development ten-cycle runs, versus 0/6 without the transform.
Saved actor observations and removed offsets make this change inspectable.

This is specific to the pinned straight cyclic gait; it is not a general
body-relative navigation observation or a turning mechanism. Future gait targets
still supply external timing and trajectory information. The deployment route
must resolve that dependence explicitly when introducing movement commands.

The first long-horizon aggregation round collected 21,678 teacher-labelled
decisions with 10,739 teacher-executed actions. A subsequent unassisted collection
queried the teacher on the student's own states. Assisted collection rates never
appear as student success. Source/data hashes and resume parents live beside each
checkpoint.
