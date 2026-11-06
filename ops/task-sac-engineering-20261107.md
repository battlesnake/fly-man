# CPU SAC update and restoration engineering

Declared before execution, following passed native recorder and stochastic graph
interface checks. This is not production learning or an admitted checkpoint.
Reuse actual graph, physical normalization, group mapping and qualified sources;
do not repeat their earlier checks or physical cases. No CUDA or new physics.

New `human_fly/task_sac.py` implements conventional twin Q critics, target critics,
reparameterized graph actor, automatic temperature and target interpolation.
Critics see normalized physical input/current command and138 executed groups.
Physical termination removes bootstrap; external truncation uses the actual next
state. No teacher, pose/style loss or actor shortcut. Actor updates freeze critic
parameters while retaining action gradients. No BatchNorm/CrossQ/DEP changes.

Three focused tests cover Bellman boundaries, target/no-critic-gradient behavior
and restore refusal. Then `scripts.qualify_task_sac` reads52 existing engineering
transitions: the two8-step original recorder paths and36-step fall episode. No
duplicated restore segments, tails, injected fault or old bank labels are used.
These remain ENGINEERING ONLY and excluded from future production replay.

Use the real graph, actor seed71107011, critics256/256 and seed71107012, batch16,
Adam3e-4, gamma.99 per20ms, target interpolation.005, initial alpha.01 and target
entropy-138. These are a numerical check configuration, not a declared useful
learning budget or validated objective. Run8 actual updates, saving a disk
snapshot after4, then create fresh modules and restore that snapshot plus the
separate minibatch RNG and run the same remaining4. Exactly12 engineering updates.
Require bit-exact actor/twin/target/temperature/three-optimizer/sampling-RNG state,
minibatches and metrics, with localized mismatch paths; never loosen tolerances.
All resulting tensors are excluded from production initialization. No automatic
retry after failure. Reward-scale and native/update throughput assessment,
actual GPU/pacing qualification and fixed production endpoint remain separate.

Root `artifacts/verification/task-sac-engineering-20261107` refuses overwrite.
CPU4GiB,oneTorch/BLASthread,CUDAhidden,240worker/270AIRA/600queue+execution seconds.
Scratch `/home/mark/tmp/human-fly/task-sac-engineering-20261107`. Inspect actual
reports, failures, costs, source/pin hashes and normal scope exit. Existing pins,
unopened finals and all closed campaigns are unchanged. No controller promotion.
