# What the task actor observes, and what memory would change

7 November 2026, 02:21 Europe/Tallinn. Read-only local source review and primary
source research while the fixed CPU endpoint runs. No new inference, integration,
optimizer, actor inspection or Claude consultation. The current method is unchanged.

The actor already observes muscle activation. It is therefore inaccurate to
describe this interface as a pose-only snapshot that necessarily loses all gait
state when the reference clock is removed. This does not establish that a
memoryless policy is sufficient or that the present graph can learn one.

## Source-level observation inventory

`common_native_review.raw_input` calls `free_mocap.physical_state` on the refreshed
shadow physical state, then appends the current 15 task-command fields. The raw
2,289 physical fields include pelvis height/orientation, joint positions, world
pelvis spatial velocity, joint velocities, **`data.act`**, actuator lengths and
velocities, and relative key-body positions. `TeacherWorld.refresh` copies the
integration state before position/velocity calculations on the shadow state.
This is a source audit, not another numerical timing/parity qualification.

MuJoCo distinguishes actuator activation state from excitation/control and force:
activation is an additional dynamical state for stateful actuators. Merely knowing
positions and velocities would omit it; our raw interface includes it.
[Official computation documentation](https://mujoco.readthedocs.io/en/3.2.1/computation/index.html#stateful-actuators).

| Information | Present in the task actor input? | Interpretation |
| --- | --- | --- |
| Current body configuration, velocities and muscle activations | Yes, through physical-state fields | Contains substantial information about motion and muscle response. It does not contain a privileged gait clock. |
| Current desired horizontal velocity | Yes | Stop/slow/walk intent is explicit; the reference-rate field stays zero. |
| Future pulse time, force direction/body and episode index | No | Random disturbances remain unannounced. Exact checkpoint restoration still preserves their schedule outside the actor. |
| Current applied external force or solver foot loads | No dedicated fields in this raw input | Their physical consequences can affect later body observations. Saved mechanics diagnostics are not automatically actor inputs. |
| Previous actions, rewards or a recurrent hidden state | No | Current activations carry some consequences of earlier excitation; that is not an explicit action history. |
| Fall monitor's low-posture dwell timer | No | The termination rule contains history beyond the instantaneous physical input. |

`FallMonitor` records how long low pelvis and tilted trunk persist before its
0.24-second criterion fires. `TaskRecorder` saves/restores that monitor state,
but `raw_input` does not expose the timer. The force schedule likewise has hidden
episode state. Thus exact simulator/monitor continuation is **not** proof that the
actor/critic observation is a complete Markov state. No frequency or performance
impact of these omissions has been measured in this source review.

The learner further converts observations to float32, standardizes physical
fields and clips them to [-10, 10]; raw actuator velocity is already clipped to
[-100, 100]. Those transformations can discard distinctions. The running clip
counter is an aggregate fraction, not evidence identifying which fields matter.
Do not infer a cause of falls from the scalar alone or change normalization during
the sealed run. Absolute horizontal position is omitted; for the present flat,
position-independent task that is a plausible symmetry reduction, an inference
rather than an exact-state equivalence result.

## What a recurrent comparison would actually require

Ni, Eysenbach and Salakhutdinov report that carefully implemented recurrent
model-free methods can be strong baselines across several partially observed
benchmarks. Their claim does not establish a benefit for this muscle body.
[Publisher abstract](https://proceedings.mlr.press/v162/ni22a.html).

Their released recommended implementation uses separate recurrent actor and
critic networks, action/reward/observation histories, and masks valid sequence
steps in the losses. Its update forms a sequence including the initial observation
and actual successor observations. This is more than replacing an MLP with a GRU.
[Author implementation](https://raw.githubusercontent.com/twni2016/pomdp-baselines/main/policies/models/policy_rnn.py).
The publisher abstract and implementation were retrieved; the PDF fetch timed
out, so this note does not claim a fresh full-paper reading.

Our current replay samples individual transitions uniformly. It retains episode
and tick identities, but that does not supply qualified recurrent training,
hidden-state reconstruction or target-history alignment. A later recurrent
experiment would need causal sequences, explicit reset/burn-in handling, valid
loss masks, and exact behavior/learner hidden-state checkpoint semantics. An
action-history reward or persistent exploration process would introduce additional
state requirements. Keep all motor outputs downstream of the fly graph and keep
future disturbance information out of the deployed policy.

The old GRU imitation endpoints tested a different objective and sequence recipe;
their failures do not answer this task-RL comparison. Conversely, the current
feedforward learner's early falls do not identify missing memory as the cause.
Finish the fixed endpoint and its physical review before declaring another arm.
No recurrent code, new actor feature, policy fit or altered acceptance gate is
introduced by this analysis.

Local sources inspected: `human_fly/free_mocap.py`, `teacher_distillation.py`,
`common_native_review.py`, `common_students.py`, `disturbances.py`,
`native_task_recording.py`, `task_graph_actor.py`, `task_objective.py`,
`task_replay.py` and `task_run.py`. Source identities are recorded in
`artifacts/review/task-observability-20261107/source-audit.json`.
