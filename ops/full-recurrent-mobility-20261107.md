# Full-connectome recurrent mobility replacement

The user requested broader connectivity and persistent feedback on 7 November,
after the two-hop/stateless limitation was explained. This supersedes further
shallow mobility continuations. Segment14 finished normally and was verified at 43,872 transitions/43,360 updates.
Preserve that unfinished campaign; do not launch segment15 or use its weights to
initialize this new method. Retained motor pins, unopened final
tests, old100k baseline and closed campaigns remain unchanged.

## Architecture and training to qualify

Use all 138,639 nodes and all 15,091,983 signed connections in the available
FlyWire v783 brain connectome. This does not add the fly ventral nerve cord or
make the learned human-muscle interfaces anatomically biological.
Maintain a scalar state per neuron through physical decisions, with two recurrent
microsteps per20ms control decision. Every microstep uses the full sparse operator;
there is no two-hop dependency compiler. Signed counts receive incoming absolute
row-sum normalization for recurrent dynamics, explicitly different from the old
L2 normalization. Topology and excitatory/inhibitory signs remain fixed. This is
an engineering recurrent network, not a spiking/biophysical brain simulation.

Inputs/readouts retain the existing seeded1024/512 disjoint interfaces. Only the
graph state drives138 group commands expanded to700 muscles. Learned bounded
node gains, biases and time constants permit memory at several time scales;
initial time constants span.04,.2,1,4seconds. State resets only on actual new
episodes, never at command switches, rollout boundaries or job checkpoints.

The independent-row SAC updater cannot train this stateful actor correctly.
Implement sequence PPO with64-step truncated backpropagation,16-step burn-in
where earlier rollout context is available,256-step rollouts and four epochs.
Keep physical inputs, training-only normalization, muscle groups, body, reward
and mobility command curriculum. Use actual-next-state bootstrapping on external
truncation; terminate GAE recursion at either episode ending, and do not create
fake terminals at job/rollout boundaries. Preserve partial rollouts and update
cursor as well as actor/value/optimizer, native/program state and all RNGs.
This also changes the learner, so a later improvement cannot establish an isolated
causal effect of recurrence or anatomical wiring.

Sealed fresh endpoint:131072 learning transitions,512 rollouts,8192 optimizer
minibatches (four64-row windows times four epochs per rollout), physical cap655360
including excluded75-step full-fall tails. Keep the first65536 isolated commands,
then transitions within episodes. No engineering/failed/inherited weights,
intermediate actor selection or automatic fresh retry. Production was sealed only after all actual qualification and cost measurements
passed. Two bounded CPU segments finished normally and verified at3087 total
transitions/192 optimizer windows, preserving partial collection and neural state.
Segment3 is queued as the same endpoint's exact continuation; current ownership
and results are recorded in ops/next-review-request.md and docs/progress.md.

## Required evidence before production

1. Synthetic long-chain and loopback tests: information/gradients reach beyond
   two edges and across physical decision boundaries; resets cut history and
   sequence/step execution agree. Sparse/dense outputs and gradients agree.
2. Squashed action scoring, PPO clipping, terminal/truncation GAE and sequence
   boundaries; exact optimizer/RNG/state continuation and malformed-state refusal.
3. Actual full-graph sizes, outputs/gradients, bounded state, memory and throughput.
   Never materialize a dense138639-square matrix. All engineering weights excluded.
4. Fitting-only native parity with hidden/native/program restore, full falls and
   localized mismatches. Preserve partial costs and failures; no blind replay.
5. Runner saves/restores partial collection and partial optimization exactly;
   ownership, source/checkpoint pins and ordinary-deadline admission checked.

Initial qualification/production may use bounded one-thread CPU AIRA. GPU work
needs its own full-path allocator/aggregate monitoring and synchronized5ms/10ms
pacing qualification; permission alone does not qualify this new sparse path.
Use task scratch under/home/mark/tmp/human-fly/full-recurrent-mobility-20261107.
Existing overnight8GB and08:15/08:25/08:30 limits remain. No other GPUs, agents,
priority changes or unrelated-job stopping.

After the fixed endpoint, qualify persistent-state routing through the existing
sealed600-case movement/transition matrix before endpoint physics. Preserve full
falls, actual speed/heading/contact/momentum outcomes and source-cluster intervals.
No promotion, repertoire admission or recovery-selection stage from reward alone.
Broader recurrence is a testable limitation to address, not a proven explanation
of previous failures.

Reference for sequence/episode state handling:
[TorchRL recurrent sequence training](https://docs.pytorch.org/rl/main/tutorials/recurrent_sequence_training.html).
Our implementation remains standalone; no TorchRL dependency is introduced.


## Implementation and current qualification

The implementation is separate from all prior actor files:
`human_fly/recurrent_connectome.py`, `human_fly/recurrent_ppo.py`,
`human_fly/recurrent_mobility_run.py`, `scripts/train_recurrent_mobility.py` and
`scripts/start_recurrent_mobility.py`. Eight core, two evaluation-interface and
two review-routing tests passed. Full real-graph gradients/optimizer restore, 32 native checkpoint
parity decisions, and four real CLI partial-collection/optimization continuation
checks all passed with normal exits. All engineering weights and rows are
excluded. Reports live under
`artifacts/verification/full-recurrent-mobility-20261107`. The production spec is
`artifacts/repertoire/full-recurrent-mobility-20261107/spec.json`, SHA
`ea369798d59992c886490b105041aa38e0135f40f7c6513233c4eab4d6625b34`.
The same 600-case physical endpoint review remains pending after training.

PPO settings are declared in code: Adam learning rate 0.0001/epsilon 0.00001,
clip 0.2, gamma 0.999, GAE lambda 0.95, value coefficient 0.5 multiplying the
half-squared error, pre-squash Gaussian entropy coefficient 0.001, gradient norm
limit 0.5. The entropy statistic is explicitly Gaussian, not tanh action entropy.
State gain is bounded to [0.2,1.2], bias to [-0.1,0.1], and time constants to
[0.02,5] seconds. Incoming signed weights are fixed. Tanh and convex leak keep
state bounded, which is a numerical property, not a guarantee of body stability.

Memory persists across decisions; gradient credit is truncated to 64 steps
(1.28 seconds), with up to 16 preceding steps of no-gradient burn-in. These
finite training windows do not prove arbitrarily long-term credit assignment.
A stateful evaluation adapter is prepared separately and must still receive its
native routing qualification before the fixed endpoint's 600 physical trials.
During training, inspect exposure, actual episode duration and resource costs;
do not select intermediate weights. At the endpoint, measure requested versus
actual velocities, transitions, falls, contacts and momentum with source-cluster
uncertainty. A poor result remains a poor result even if training reward rises.


Prepared endpoint evaluation CLI: `scripts.review_recurrent_mobility --training
<verified-complete-segment> --seconds 600`, under bounded CPU AIRA. It reuses the
old case recorder/reporting unchanged and changes only root, actor/spec loader,
source identities and the required native evaluation qualification. The missing
`artifacts/verification/recurrent-mobility-evaluation-20261107` gate deliberately
refuses execution before loading weights. Both new routing tests passed;
this preparation does not admit evaluation physics or intermediate checkpoints.
