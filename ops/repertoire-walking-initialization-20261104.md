# Physical-state repertoire: first walking initialization

The user requested a varied-speed movement repertoire and subsequent task-only
recovery. This bounded first fit removes online reference/phase conditioning
while preserving useful walking weights. It is not the multi-skill endpoint.
No assertion that other skills are learned follows from adding command slots.

Version `graph-physical-repertoire-v1`: 2,286 physical values, twelve explicit
skill slots and desired horizontal velocity (2). Actual qpos (excluding both
horizontal root coordinates), qvel, activation, muscle lengths/velocities and
six pelvis-relative body markers. Current-state kinematics are refreshed without
integration. No reference pose, phase, future pose, teacher action, clock or
CycleFrame. Existing teacher physical-column normalization is frozen/pinned;
reference normalizer columns never enter the actor. The saved-state audit of
the draft fields passed 36 checks; direct extraction needs separate qualification.

Start from original retained 300k, not a rejected actor. Transfer the graph,
decoder and physical encoder columns, with zero skill/velocity encoder columns.
Remove all reference/acceleration/force columns. Train the entire encoder and
138-group decoder; no eight-coordinate restriction or frozen online gait branch.
The signed graph/node gains/biases stay fixed in this first fit. The new graph
outputs alone produce all 700 actuator commands via the existing grouping.

Training data: every fourth state/action from existing physical teacher seeds
10–49; development labels seeds100–109, never optimized. Refresh physical features
from saved pre-action integration states. No teacher simulation repeated. Match
the teacher's normalized muscle commands, using the same action plus applied-
activation loss, with equal aggregate leg/upper-body weights. Add a small .01
mean-squared penalty matching the retained actor's encoded sensory activity on
the original training observations; it is an OFFLINE initialization loss only.
Future task-only continuation ends both teacher losses. Skill=walk_forward,
desired velocity=(1,0); varied speeds and other skills require new physical data.

Qualify exact physical/raw extraction, reference/clock independence, physical
normalizer parity, absence of a motor bypass, real optimizer updates and exact
8→12 update optimizer/RNG continuation. Engineering weights never seed the fit.
Fixed fresh endpoint: 4,096 Adam updates, batch32, learning rate3e-5, seed411,
gradient norm1.0. Do not select intermediates or claim lower label loss is walking.
CPU-only bounded scope, memory3GiB maximum, runtime<=20min; checkpoint every512
updates. Ordinary timeout may resume only the same endpoint with RNG/optimizer
restoration. Preserve failed attempts and both retained controller pins.

At completion evaluate native muscle-driven motion on development seeds100–105
for16s with full falls, using the same reset states but no live reference during
actor execution. Compare against recorded original300k calm results. The first
admission gate is no reduction in its5/6 calm survivors, finite dynamics and
actual forward progress. No push/multi-skill capability claimed by this gate.
Reject if it fails; study representation/control errors before downstream RL.
