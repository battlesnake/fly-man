# Repertoire research and decisions — 6 November evening

This is new research after the user's explicit request to keep working and
discussing with Claude. It does not claim that the gaming interval contained
research. Sources were checked on 6 November. No old physics or fitting was
repeated; the evidence below distinguishes published results, local observations
and proposed tests.

## What the literature changes

| Source | Checked result | Implication and boundary here |
| --- | --- | --- |
| [KINESIS, sections III-C–E](https://arxiv.org/html/2503.14637v2) | Diverse motion imitation is followed by task fine-tuning. Goal reaching replaces reference targets with current body positions plus a root goal, and replaces tracking rewards with task rewards. Direct muscle activation outperformed its PD alternative in one comparison. | Supports a separate task-learning stage. Does not establish that action regression alone transfers a repertoire to push recovery, or that muscle PD is essential. |
| [MuscleMimic, sections 2–3](https://arxiv.org/html/2603.25544v1) | Full-body imitation uses a different 416-muscle embodiment and large-scale on-policy training. Throughput is measured on an H100 80GB. The jumping example scales maximum muscle forces fivefold. | Useful pipeline ideas, not a portable checkpoint, desktop throughput promise or evidence for jumping with our unchanged body. Its PPO epoch findings are not a prescription for supervised imitation. |
| [MuscleVAE](https://arxiv.org/abs/2312.07340) and [author poster](https://pku-mocca.github.io/MuscleVAE-page/static/poster_sa_v3.pdf) | Combines a muscle-space PD interface, latent skills, fatigue dynamics and model-based learning. | A coherent alternative control formulation; a latent model cannot be assumed to create successful skills from failed demonstrations. It would be a separately qualified method. |
| [DEP-RL, sections 5.4 and robustness](https://arxiv.org/html/2206.00484v2) | Explores coordinated muscle activation and reports locomotion robustness to altered terrain. Its locomotion examples include an 18-muscle human and 120-muscle ostrich. | Makes structured exploration worth considering. Terrain results are not a demonstration that diverse imitation improves human push recovery. |
| [MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc/blob/main/docs/OVERVIEW.md) | Supports derivative-free spline-control search, including predictive sampling and CEM, using simulator rollouts. | Native search is a legitimate offline generator. It still needs useful action directions, full muscle state restoration and measured cost; no automatic real-time or recovery guarantee. |
| [DAgger](https://proceedings.mlr.press/v15/ross11a.html) | Addresses the distribution induced by the learner's own actions. | Expert-state volume and student-state coverage are different interventions. An unreliable teacher's actions do not become valid recovery labels merely because the student visited the state. |

These publications make successful movement acquisition and task-driven feedback
plausible research directions. None of the reviewed evidence establishes our
specific causal claim that adding a repertoire improves recovery through the fly
graph. A paper's animated skill gallery is not that comparison.

## New local checks

The released teacher configuration points to one default `walking_gait.npz`,
uses pose, relative-body and pelvis tracking rewards, and clips normalized inputs
at 10. Its observation contains reference poses, but no explicit desired-velocity
command. A target input is not proof of competence on novel targets. The listed
50M training timesteps describe configuration, not verified checkpoint exposure.

The trajectory reader rounds time queries to stored frames. The new speed editor
preserves that reader and uses one warped clock for all reference fields. This
avoids introducing a new interpolation method, but does not guarantee smooth
poses or dynamic feasibility. Nonzero action response on a frozen snapshot would
show influence, not useful physical control. A reference pulse may produce a
position lag, altered cadence, braking, or a fall; these must be distinguished.

Checked `sequence_bank.py`: each saved teacher action is asserted exactly equal
to its 138 representatives expanded back to 700 muscles, and controls receive the
same check. The proposed concern that group averaging discarded teacher action
information is not supported for this bank. It uses exact representatives.

Checked `common_fit.py`: GRU training resets state for windows with up to 32
context and 32 target frames; native evaluation carries state for the episode.
The context is real burn-in, not absent. A mismatch between this training history
and longer running histories remains a hypothesis, not a diagnosis of the GRU
results. [R2D2](https://willdabney.com/publication/r2d2/) supports taking recurrent
state handling seriously in a different learning setting; it does not establish
that our window length caused the falls.

The new saved-log audit is
`artifacts/review/repertoire-research-20261106-evening/optimization-exposure-audit.json`.
It reads the existing routed 27-model summary and final-segment metric files,
hashes its inputs, and performs no inference, physics or optimization. Nominal
target-frame exposure per dataset row was 122.95 / 12.29 / 1.23 at the three doses.
This is arithmetic, not measured uniform coverage or independent examples.

For graph fits at 160k and 1.6M, the median loss of the last 16 logged minibatches
was 14.2–17.7% below the preceding 16. The logged minibatches differ; this is not
a convergence test, held-out loss, or evidence that longer fitting would walk.
It does show that "more data did not help at fixed exposure" must not become
"more useful data and sufficient optimization cannot help." No failed endpoint
is resumed or selected from this observation. The final short GRU continuation
has insufficient logs for this comparison and is explicitly excluded from it.

## Next decisions, before more training

1. **Establish command authority.** Finish the unchanged speed-editor routing
   check. Then declare one small native speed-response screen with matched starts
   and unedited controls. Measure actual COM velocity, cadence, support/contact
   events, task displacement and stable return after the pulse; retain full falls.
   A changed action or target position is not acquisition. If there is no useful
   stable response, stop treating this teacher as a general movement generator.
2. **Generate the movement before fitting it.** Lateral foot editing needs joint,
   equality, clearance, reference-geometry and plant-noninterference checks, then
   physical execution. If this fails, choose between native search and a task-RL
   generator based on measured useful control directions and cost. Do not keep
   enlarging small offset searches without a new testable reason.
3. **Separate the student failure.** Before a large repertoire comparison,
   distinguish inadequate fitting, hidden teacher information, learner-state drift
   and recurrent-state mismatch. Preserve the existing endpoints. Any future
   optimization-budget experiment must be a fresh declared arm, not extending
   rejected weights until a favorable result appears. More teacher queries are
   not enough where takeover itself fails.
4. **Test transfer with a controlled comparison.** Once demonstrations are
   physically admitted, compare walking-only, equally sized additional walking,
   and diverse movements under matched initialization, target exposure, commands
   and normalization. A separate recovery-state arm tests coverage rather than
   silently mixing that benefit into "diversity." Subsequent task-only learning
   ends teacher losses. Use the existing 30-second outcomes and source-cluster
   uncertainty; a weak calm walker cannot establish strong recovery transfer.

The anatomy question is separate: no shuffled/null-graph control has yet shown
that anatomical wiring is the cause of improvement. Neither a conventional
teacher's success nor a graph student's failure answers it. The main learned
motor path remains through the graph, with conventional models labelled controls.

## Discussion and execution status

The new private project brief was blocked by automatic approval review and remains
unsent. A safer public-only consultation contains paper links and generic causal
design questions, no local project code, results or identifiers. Its exact input
is `artifacts/review/repertoire-research-20261106-evening/round2-prompt.txt`.
Claude had no tools, repository access or subagents. Two public-only exchanges
are COMPLETE, with exact prompts, replies and normal-exit receipts in that
directory. I challenged the first reply rather than treating it as an authority:

- It initially claimed that losing performance when masking commands would show
  an interface effect rather than learned dynamics. It retracted that inference:
  masking can remove necessary intent or create off-support inputs. Match command
  information in training; do not introduce a mandatory masking experiment here.
- It corrected the distinction between a reference-fed offline generator and
  kinematic replay. The former remains permitted; the physical body must be fully
  simulated. Native evaluation is required: its later suggestion of accepting a
  scoring model for feasibility is rejected for this project.
- It corrected the claim that performing a task logically requires reward-based
  training. Supervised learning can produce task behavior. Our planned later
  task-only stage is a method choice and user requirement, not a theorem.
- It agreed that training randomness and shared source families both matter,
  and that pre-disturbance falls belong in unconditional outcomes. Its generic
  effective-sample-size shortcut is not a calibrated interval method. Keep
  per-seed results and source-cluster uncertainty; plan any combined inference
  explicitly rather than treating thousands of paired trials as independent.
- A diversity × recovery-training design can test complementarity once there is
  a competent baseline. Match a declared resource axis and disclose the others;
  equal labels, optimization, simulation and wall time cannot all be guaranteed.
  Its final suggestion to postpone task RL until that comparison succeeds is
  circular if task RL is needed to obtain the competent baseline; reject it.

Both replies explicitly acknowledged that Claude had not read the papers. The
source verification in this note was performed locally, separately from its
methodological advice. Total AIRA execution112.700s, peak201,478,144bytes under
512MiB per call; zero GPU/physics/optimizer. CLI list-price estimates sum to
$0.1357445, not verified account billing. `consultation-complete.json` binds
both replies and confirms that the private brief was not transmitted.

The original speed-interface job exhausted its 600-second queue allowance with
exit124, an empty scope summary and no qualification directory. No test or model
ran. The no-work admission receipt is preserved under `artifacts/runtime/`;
this is not a failed actor. The unchanged check subsequently passed with an
1800-second admission allowance and unchanged180s worker/210s AIRA/3GiB limits.
Four unit tests and12 teacher queries completed, zero physical integration.
Exact zero-edit output and unchanged plant/measurement/student inputs passed.
Edited references changed some actions by1.54–1.97 on the[-1,1] scale in the
nonzero frozen-state probes. This rules out complete reference insensitivity in
these samples, not instability or off-support behavior. Full scope11.014s,
peak2,515,316,736bytes. Report and `verified.json` are under
`artifacts/verification/reference-speed-interface-20261106`.

At19:40 both owned AIRA sections were empty; no GPU was used. The subsequent
fixed native experiment is now complete, as described below.

## Native speed-response result and method decision

The separately declared screen ran four fitting starts at reference rates1/.8/.6.
All12 assigned trials completed, including three full falls, with zero numerical
or teacher-chart faults. New recorder routing matched8 direct teacher decisions
exactly in actions, qpos and final integration state. Total1991 decisions includes
those16 engineering decisions. No student optimization or new fitting labels.

| Reference rate | Stable final second | Physical falls | Active speed reduction versus matched control |
| --- | ---: | ---: | --- |
| 1.0 control | 4/4 | 0/4 | 0 |
| .8 | 4/4 | 0/4 | .014–.071m/s |
| .6 | 0/4 | 3/4 | −.050–.148m/s |

All eight edits fail the unchanged acquisition criteria. The .6 trial without a
fall still fails return to the original walking envelope; remaining upright is
not the entire predicate. The three falls occur at1.86/2.08/2.26s, after reference
rate returns to one at1.6s. That timing does not establish causation or isolate
pose sampling from accumulated phase lag. All four baselines were admissible.
The window for active speed scoring remains.4–1.4s; later slowing during a fall
cannot be substituted for success. Some counted loaded steps precede the edit;
they cannot by themselves demonstrate a newly acquired braking step. No trial
passes even the speed requirements, so this limitation changes no verdict.

This route influences the physical plant, but does not produce admitted braking
demonstrations at the declared settings. Close this screen rather than enlarge
the rate grid automatically. It neither tests nor disproves a learned repertoire's
benefit. Report, immutable traces and verification receipt:
`artifacts/teaching/reference-speed-20261106/screen-1`. Scope32.211s,
peak2,050,723,840bytes under3GiB; no GPU. All-trial rendering is COMPLETE:
all12 ordinary/final frames passed software SwiftShader over loopback HTTP.
Both plots, stable mild edit, upright non-return trial, all three final falls and
zero-force/COM overlay were visually inspected. Scope82.465s,
peak741,453,824bytes; no browser failures. See `viewer/pipeline-complete.json`.

The next method choice must address the missing task competence. Two distinct
routes remain: (a) closed-loop native action search whose physical continuations
actually acquire the commanded movement; (b) a task-trained controller, with the
graph retained for deployed muscle control. The failed small muscle-offset search
and this failed reference edit are not reasons to assume either route will work.
They do rule out simply fitting their failed trials as successful new skills.

### Local task-learner compatibility audit

Read `human_fly/ppo.py`, `recovery.py`, `native_recovery.py` and `common_students.py`
without executing their learners. The old PPO route retains the cyclic-reference
observation, fixed1m/s command, optional teacher/action anchors and a soft pose
reward. Its resume contract restores optimizers but starts new physical episodes;
it is not exact simulator continuation. The native vector collector also targets
the older readout interface. Merely setting an anchor weight to zero does not
produce the requested current-body, phase-free task-only experiment.

The current common student supplies the physical-state/graph route and command
fields, but the completed bank fixed those fields to walk-forward/1m/s/rate1.
Their existence is not trained authority over other desired velocities. Reuse
and qualify these fields rather than silently add a teacher clock. Its sealed
campaign and failed endpoints remain closed. Its supervised losses
and night-only execution path do not automatically qualify a new task learner or
daytime GPU use. Reuse qualified body/state restoration and physical measurements,
not an incompatible training command. Do not transfer the older scalar-root
collector's reset data into the quaternion body.

Before choosing or launching another learner, make the following contract concrete:
current physical state plus an explicit desired velocity/heading; all actor
commands through the graph; current-body integration, activation and measurement
state restored together; a task reward with zero reference queries, pose/style
losses or teacher anchors after the declared task-only boundary. Initializers must
be fresh or explicitly admitted, never one of the rejected27 endpoints. A teacher
may initialize physical fitting states without being queried for online actions.
Observe and count failures on learner-induced states; expert-only volume is not
that coverage. A short engineering run qualifies the implementation only.

Choose the optimization method and fixed physical/update budgets before its
production run, using measured native cost and memory. The earlier research review
already identifies off-policy replay as a candidate; changing to SAC/CrossQ is not
by itself a cure for inadequate control or poor objectives. The fair scientific
question remains task outcome per declared resource budget. Reuse existing30s
development statistics and preserve finals; do not condition reported recovery
on surviving until a push. Larger repertoire-transfer comparisons require actual
competent movements first, but task learning need not wait for such a comparison.
