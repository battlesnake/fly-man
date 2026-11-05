# Decisions and scope

Recorded from the conversation through **2026-10-29**.

## 4 November learning direction

The user proposes using the teacher to establish walking and other useful
movements, then training for task progress and balance without the teacher's
clock. Dance/martial-arts primitives may broaden available footwork and upper-body
responses. We are investigating a reference-free state-and-command controller
with a compact initial repertoire; this is not a completed implementation.
IK is a retargeting tool, followed by muscle-driven physical qualification.
The existing fixed-clock correction experiment is deferred as the default next
production launch. See [the design and bounded preparation](../ops/reference-free-repertoire-20261104.md).

## Accepted project direction

| Decision | Consequence |
| --- | --- |
| The goal is an entertaining fly-man in a simulated room. | Prioritize a readable character and believable physical interaction. |
| It walks toward apparent exits, including occasional mistakes at glass. | Train navigation and preserve useful visual ambiguity. |
| It avoids swatters and can run when one approaches. | Learn speed changes, turning, and threat response. |
| Existing walking/running motion should supervise learning. | Use reference-motion imitation and available controllers as teachers. |
| Exact human gait is optional; upper-body involvement is required. | Prioritize articulated torso/arm control for balance, recovery, turns and speed changes now. |
| Accurate current limb/body state and attitude are acceptable inputs. | Proprioception and balance feedback can remain available at runtime. |
| Gestures come after actual swatter hits and are trained last. | Seeing a swatter primarily motivates avoidance; contact creates the gesture context. |
| Actor and audience can see differently shaded versions of the room. | Use separate appearances with consistent geometry and events. |
| The actor gets a small colour image. | Separate semantic masks are not the final actor input. |
| Swatter and female-fly-poster colours may be similar. | Distance and visual degradation may create confusion. |
| Glass and openings can look similar. | Do not give the actor an explicit passability answer. |
| Faint horizontal wall stripes are useful. | Include broad low-contrast visual orientation cues. |
| Average/blur downsampling and slight noise are wanted. | Make visual degradation an explicit, configurable part of the observation pipeline. |
| Selected runs must be viewable throughout development. | Capture representative progress and failures with enough context to inspect them. |
| Interactive demos are an eventual goal. | Plan reusable recording, observation, and simulation interfaces from the start. |
| Unthrottled RTX 5080 training uses 00:30–08:30 Europe/Tallinn. Paced heavy daytime training is permitted below 10 GB aggregate project VRAM with frequent GPU yields; modest CPU/light GPU and rendering remain permitted (updated 2026-10-30). | Keep the 8 GB overnight limit and 08:15/08:25 shutdown margins. Daytime mode synchronizes CUDA and sleeps between small work blocks; preserve desktop responsiveness. |
| Add multiple jabs/pushes/shoves with random spacing, directions and strengths, including very strong shoves (2026-10-30). | Save seeded schedules and per-pulse recovery; seek physically verified quick recovery steps with torso/arm correction. Do not infer success from arm movement or survival alone. |
| Local RTX 5080 use is limited to 8 GB VRAM during that window. | Budget aggregate usage, begin small, and establish monitoring before GPU experiments. |

## Main technical intent

The intended motor-learning milestone is a fly-connectome policy producing human
muscle control through a small output mapping. A conventional human controller may
provide demonstrations and action targets during training.

A fly policy that only selects speed/turn commands for an independent walking
controller is a useful integration baseline or fallback. It is a different level
of control and should be identified clearly. Do not silently substitute it for the
intended motor-learning milestone.

## Earlier suggestions that are no longer the main plan

| Earlier suggestion | Current status |
| --- | --- |
| Build a standalone gesture-hand demo first. | An alternate experiment; the selected project starts with locomotion. |
| Show a swatter and immediately make a rude gesture. | Superseded by avoidance on approach and gestures after a hit. |
| Use separate category masks as policy inputs. | Superseded by the explicit choice of a small RGB image. |
| Start with every muscle and all behaviours at once. | Use a curriculum and a smaller locomotion feasibility test. |
| Make a low-level walking controller permanently handle all movement. | Keep as a labeled baseline/fallback; teacher-guided fly motor learning is the intended path. |

## Proposed defaults, not settled requirements

- Start with a 64×64 RGB observation; compare 32×32 after a working baseline.
- Begin with a single forward-facing camera. Camera field of view and head motion
  remain to be chosen.
- Begin motor validation on the 100-muscle locomotion body, then move to the full
  body when arm control matters. The initial test is complete; the user has now
  explicitly requested that transition for balance and steering.
- Use a differentiable graph or rate model for training before considering a full
  spiking implementation.
- Keep anatomical graph connectivity fixed initially; train neural-update and
  interface parameters. The exact parameterization is open.
- Start with an already-open patio door. Learning to operate doors is an extension.
- Treat the female-fly poster as an optional distraction. Its attractive value and
  any associated behaviour need an explicit training objective.
- Keep visual noise mild and tune perception separately from motor competence.
- Begin with local checkpoint-review pages and videos, then add replay inspection
  and live interaction. Detailed interface and cadence proposals are in the
  [visualization plan](visualization-plan.md).

## Open implementation choices

1. **Dataset:** FlyWire offers the most direct path to existing neural/control
   precedents; MaleCNS includes the nerve cord. Choose after the first reproduction
   and data-interface assessment.
2. **Graph model:** full graph, selected circuits, or a staged expansion; fixed
   aggregation versus constrained trainable edge gains; amount of temporal state.
3. **Output:** individual muscle activations versus a limited number of muscle
   synergies with a decoder.
4. **Motor teacher:** checkpoint compatibility and whether a new teacher must be
   trained for the selected body and observation space.
5. **Motion coverage:** source and retargeting of run, turn, stop, and transition
   examples.
6. **Visual mapping:** direct learned RGB encoder into neural inputs, or adaptation
   of a fly visual-circuit model.
7. **Vision timing:** resolution, camera settings, update rate, blur, averaging,
   noise amplitude, and temporal filtering.
8. **Impact behaviour:** collision severity, recovery expectations, and which
   gesture to use after which event.
9. **Hardware:** CPU capacity and measured combined-loop throughput within the
   authorized 8 GB local RTX 5080 allowance. Larger GPU tiers remain hypothetical.
10. **Visualization:** evaluation cadence, retention limits, local versus browser
    live interface, and achievable interactive latency. The need to observe
    selected runs and eventually interact is settled; these implementation details
    remain open.

## Interpretation rules

- Attribute mistakes to observed policy behaviour and the chosen input pipeline.
  Do not assume they emerge automatically from fly wiring.
- Keep a record of what is measured anatomy, what is learned, and what is authored
  for the experience.
- Treat all compute estimates as conditional until a benchmark exists.
- Count a walking demonstration only when muscle actions drive the physics. Direct
  pose playback is a separate visualization mode.
- Do not treat a proposed default as a new user constraint or ask repeatedly about
  choices already recorded above.
