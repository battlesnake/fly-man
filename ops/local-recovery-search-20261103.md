# Bounded local recovery teaching search

Declared before execution. This is an offline teaching diagnostic, not a learned
controller or a replacement for the active conditional PPO endpoint. Complete
that endpoint and its physical gate before launching the search. No development
or final-test states participate in search.

## Question and fixed scope

Can a short, smooth command correction around the frozen qualified graph's
feedback produce a physically verified lateral recovery on training states?
The existing teacher supplies few useful lateral examples. A successful local
search would establish an available teaching trajectory, not generalization.

Use the pinned supervised graph readout (SHA256 `80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18`),
training phase seeds **761 and 762**, and right-upper-arm forces **[0, ±50, 0] N**
from **1.4 to 1.52 s**: four moderate 6 Ns cases. These are not the strong final
goal. No unseen final-test data are opened.

Search four interior command knots in the first eight qualified teacher-residual
coordination modes. The intervention is zero through 1.4 s, has interior knots
at 1.6, 2.2, 2.8 and 3.4 s, and is zero again at 3.6 s. Interpolation is linear;
the graph keeps supplying fresh feedback throughout. Bound mode coefficients
to ±.08 and command offsets to ±.10 before ordinary environment action clipping.
Initial independent coefficient std .025. Deterministic CEM uses **24 proposals
per generation, four generations, six elites**, mean/std smoothing .5, minimum
std .003, and private seed 271103 plus case index. Include the unchanged graph
and the current best candidate explicitly in every generation. This is ordinary
bounded CEM inspired by trajectory-search work, not an iCEM reproduction.

Every proposal runs native float64 physics from a fresh full environment reset
and replays the closed-loop prefix. There is no partial physics-state restore.
Use the existing centroidal reward sum over at most 16 s, including the existing
fall penalty; stop search simulation at first physical fall. Reject numerical
failures. Evaluate the complete unassisted continuation after 3.6 s, not only
the intervention window. Save every candidate, objective and outcome.

## Qualification and evidence

Before search, test schedule bounds, zero/expired interventions, deterministic
RNG/elite handling, and actual native zero-plan parity against completed frozen
probe records on the two negative-Y cases. Require identical commands and native
qpos/qvel/activation prefixes, force timing and fall time. Verify reset/replay
repeatability and that positive plans actually change bounded commands without
changing the pre-intervention prefix. Qualifying fixtures are not selected plans.

After search, record and independently replay each winner and unchanged control,
with full falls and all applied forces. Require survival through 16 s and the
existing stability band for the final 2 s before calling a trajectory a useful
recovery example. Report speed, net and segment angular momentum, foot contacts,
intervention energy and longest stable tail. Verify the plan is exactly zero
after 3.6 s. No quick-step claim without matched contact/timing/placement evidence.
No searched plan is automatically a demonstration target or a promoted actor.

Use bounded AIRA CPU jobs with at most two simulation workers and two Torch
threads, four native environments, zero GPU. Budget approximately 0.3 million
decisions / one hour; actual throughput must be measured. Stop by the overnight
deadline. Preserve failures and partial search generations without treating them
as completed comparisons. Distillation would need a separate declared endpoint
and the same independent physical gates.
