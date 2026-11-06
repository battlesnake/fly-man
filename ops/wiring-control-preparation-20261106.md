# Wiring-control preparation — no new learner

The matched fresh graph/MLP/GRU campaigns remain sealed and active. This isolated
preparation implements two null-wiring constructors and a fixed-interface audit;
it does not train, evaluate an actor, touch fitting data or change current sources.
The main motor path remains through the graph. No anatomical advantage is claimed.

Use the existing row=postsynaptic/column=presynaptic convention. The degree control
swaps sources between two same-sign edges. It exactly preserves each neuron's
positive/negative incoming and outgoing edge counts and the incoming weight
multiset. Existing self edges are frozen; duplicate and new self edges are refused.
Outgoing weighted strengths can change. A bounded accepted-swap count is not proof
of mixing or uniform sampling. Exhaustion raises with attempt/acceptance counts;
never adopt an unfinished candidate as the requested construction.

The second null samples off-diagonal coordinates without replacement, retaining
node count, edge count, global signed weight multiset and existing diagonal.
It deliberately changes signed degrees and individual-neuron sign/weight patterns.
Future full-graph preparation starts from pinned signed counts and applies the
same incoming L2 normalization; it must report the resulting differences.

Keep the ORIGINAL 1024 input and512 output neuron IDs for every control. Never
silently reselect reachable outputs after rewiring. Report two-step reachability,
compiled shapes/edge counts and effective gain/bias neurons for each fixed graph.
Different compiled authority remains a confound to report, not hide with a new
interface seed. Several prospective null seeds will be required; no topology is
chosen from physical performance. Encoder/decoder-only and recurrent-graph arms
remain separately specified future work, not implemented by these utilities.

Six CPU fixture tests cover signed-degree/weight/diagonal preservation, graph
immutability, deterministic local RNG, failed bounded swaps, unique random edges,
explicit disconnected outputs and malformed-input refusal. Actual test results
must be read before claiming this preparation passed. No real graph generation,
GPU path, optimizer, native rollout or null actor is qualified by these fixtures.
Real-graph cost/structure and actor output/gradient/optimizer qualification are
required before declaring any production null campaign. Current comparisons and
the privileged teacher baseline proceed unchanged.

CPU-only tests use bounded AIRA, one BLAS thread,512MiB, task scratch under
/home/mark/tmp. Existing night deadlines, pause markers and no-duplicate rules
apply. Keep all retained pins and unopened final tests unchanged.
