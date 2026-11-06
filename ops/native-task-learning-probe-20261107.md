# Integrated native task-learning cost probe

Declared before execution. CPU-only engineering, not a production learning
endpoint or recovery evaluation. Reuse passed recorder, actor, SAC and replay
interfaces without repeating their tests. No old/failed/engineering weights
initialize this probe. Its fresh weights and newly recorded rows are discarded
from production. No teacher actions/reference queries after physical reset.

Use the real graph, existing physical normalization and138-to700 group mapping.
Fresh actor71107051, critics71107052, behavior RNG71107053, replay RNG71107054.
Dense compiled graph arithmetic was separately qualified; CPU only here.
Unchanged physical reward, gamma.999, initial alpha.001, target entropy-138,
Adam3e-4, critic256/256, target tau.005. Batch16, eight updates after learning
decisions32,44,56,68,80,92,104,116. Fixed128 learning transitions, replay capacity128.
No previous demonstration rows or teacher target loss. This tiny schedule is
for timing and integration checks, not a useful training dose.

At most eight fitting reset cases: source30..37, index311+7*episode, command
velocities(1,0),(.7,.1),(.7,-.1),(0,0) cyclically. Odd episodes get a lateral20N
thoracic pulse at.20s for.10s, even episodes calm. These are fresh actor cases,
not repeated historical reviews. Each episode has an external64-tick recording
limit, physical falls terminate sooner. Preserve75 held-last-graph-action tail
decisions for every observed fall, EXCLUDED from replay. Maximum128 learning+
8*75tail=728 actual physical decisions. Refuse further work if eight resets,
internal210s deadline, changed pause/hold or numerical fault prevents completion;
preserve all partial cost and never automatically replay it.

At decision64, finish the recorder segment and save the full native snapshot,
learner/threeoptimizers/sampling RNG, separate behavior RNG and host replay. If
that step ended the episode, finish its tail and initialize the next fitting
reset before saving. Reconstruct fresh learner/replay/recorder objects from disk
and require exact saved learner state, behavior RNG, actual input, integration
state, command, monitor/measurement/force continuation metadata before continuing
the remaining64 decisions. No branch repeats physical integration. This proves
a combined state round trip; the independent recorder/learner checks established
their continuation parity. It is NOT a new uninterrupted-versus-resumed trajectory
comparison or permission to resume a failed production actor.

Report initial setup, resets, inference, recorder, replay, updates, checkpoint
and tail costs separately; actual episodes/falls/reward/normalization clipping,
zero teacher queries, numerical invalids and source/data/pin hashes. No success
gate based on reward or subsecond engineering episodes. CPU6GiB, one thread,
CUDAhidden,210internal/240worker/270AIRA/600queue+execution; scratch under
/home/mark/tmp/human-fly/native-task-learning-probe-20261107. Root
artifacts/verification/native-task-learning-probe-20261107 refuses overwrite.
GPU production pacing/admission stays open; this probe does not qualify it.
