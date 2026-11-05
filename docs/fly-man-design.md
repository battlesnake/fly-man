# Fly-man room demo

## Intended experience

A physically simulated human, controlled by a trainable fly-connectome network,
tries to leave a simple room. It can walk, turn, stop, and run. It sometimes heads
toward glass or misses the center of an opening. Approaching fly-swatters provoke
avoidance or flight. A real swatter collision may eventually provoke an indignant
gesture after balance recovery.

The body should move competently enough for its decisions to be readable. Much of
the comedy should come from perception, delayed decisions, distractions, and
physical interaction. A character that constantly falls before making a decision
does not achieve the intended experience.

Possible sequence, not a scripted requirement:

1. A bright region attracts the character.
2. It walks toward a window and contacts the pane.
3. It backs away and searches again.
4. A similarly coloured distant object initially resembles an attractive poster.
5. As the object approaches, its motion makes a swatter threat apparent.
6. The character accelerates away, perhaps choosing the wrong bright opening.
7. After an actual strike it recoils, regains balance, gestures, and resumes escape.

## World and physical interaction

Start with a small room containing:

- Solid walls and a floor.
- One already-open doorway or patio door leading to an exit region.
- Windows and/or a closed glass patio door with outdoor scenery visible beyond.
- Faint horizontal wall bands.
- A movable swatter, initially with simple scripted trajectories for training.
- An optional poster or display carrying a female-fly image in the audience view.

Add furniture only after basic navigation works. Randomize room layout, opening
position/width, starting pose, lighting, and threat trajectories during later
training and evaluation.

Verify collision proxies and collision masks for the torso, head, limbs, walls,
panes, and swatter. Visible geometry alone does not establish that contact is
being simulated. Glass must physically block the body while an opening permits
passage. Start with manageable contact speeds and increase difficulty as recovery
improves.

Opening handles or moving a closed door is outside the first room task. Falling
may initially end an episode; getting up requires a later skill.

## Two appearances of one world

The audience and actor views share world state, geometry, object motion, and
contact events, with correct occlusion for each camera. Corresponding realistic
and simplified image passes can use matching camera transforms. The audience may
also use independent inspection cameras without moving the actor's camera.

| Scene element | Audience appearance | Proposed actor appearance |
| --- | --- | --- |
| Swatter | Recognizable swatter and handle | Flat coloured head/silhouette, approximately rectangular where its orientation permits |
| Female-fly poster | Detailed fly photograph or illustration | A solid coloured panel similar in colour to the swatter |
| Walls | More realistic room materials | Muted surface with faint horizontal bands |
| Floor | Realistic floor material | Simple muted surface with enough visible structure for motion cues |
| Open exit | Outdoor scene | Bright region and frame/edge cues |
| Glazed exit/window | Outdoor scene behind glass | Similar bright region; subtle frame, reflection, or edge cues |

Object colours carry deliberately supplied semantic information. The policy still
has to learn the association between a coloured spatial pattern, its movement,
and useful action. Neither the colour nor the connectivity inherently means
"swatter," "female fly," or "exit."

Simplify material appearance in the rendered scene. Avoid adding an overlay that
makes an occluded swatter visible through a wall. A swatter rotated edge-on should
project differently from one facing the camera.

## Actor vision: small RGB image

A separate [calibration fixture](vision-calibration.md) now implements the first
64×64 RGB version, with paired appearance passes and contact/occlusion checks.
It is not connected to the walking actor yet. The rest of this section describes
the intended integration and calibration choices.

The accepted representation is **a small colour image**, not per-category masks
or object records delivered to the policy. A proposed first size is **64×64 RGB**;
32×32 is an evaluation setting, not a settled requirement.

Proposed processing order:

1. Render the simplified actor scene at a sufficiently higher resolution.
2. Apply a modest spatial low-pass blur.
3. Reduce resolution with area averaging or another defined averaging filter.
4. Add slight bounded sensor-like noise in a documented intensity scale.
5. Clip to the valid range and normalize consistently for the neural input.

Choose the exact filtering order, strength, colour space, and noise distribution
during calibration. Record them with each checkpoint. Begin with noise disabled
to validate the pipeline, then enable the selected mild noise for training and
evaluation. Use seeded noise in repeatable comparisons.

### Why distance can create ambiguity

Shrinking an object does not automatically change a perfectly preserved solid
colour. Blur and averaging mix its colour with the background as its projected
area becomes small. Similar colours, weak shape evidence, and slight noise can
then make a distant poster and swatter hard to distinguish. Closer objects occupy
more pixels and reveal more shape and motion information.

This ambiguity should be measured with rendered examples and trained policies.
Do not implement a hidden rule that randomly flips object identities while
presenting it as a visual error.

### Glass and opening ambiguity

Keep the actor appearances of glazing and genuine openings sufficiently similar
to permit mistakes, while allowing some learnable evidence. The policy may use
frames, parallax, weak reflections, memory, and physical contact.

An explicit open/closed label, exact collision-distance image, or perfect
passability map could eliminate the intended uncertainty. Such information may be
used by training rewards or a privileged critic, but is not part of the chosen
runtime actor observation.

### Wall stripes

Use broad, faint horizontal bands at consistent world heights across walls. They
should survive downsampling over useful viewing distances. Slightly unequal
spacing can reduce ambiguity from a perfectly repeating pattern.

The bands provide visual references during head tilt, vertical bobbing, and motion
relative to a wall. Room corners and doorframes add vertical references for turning
and sideways movement. Stripe contrast should not overwhelm the object colours.
Keep wall treatment consistent around windows and doors so that stripes do not
become an accidental passability label.

### Configuration knobs

| Parameter | Purpose |
| --- | --- |
| Image resolution | Amount of spatial detail |
| Blur/downsampling filter | Small-object mixing and alias suppression |
| Noise amplitude and temporal behaviour | Mild sensory uncertainty |
| Swatter/poster colour separation | Difficulty of distinguishing distant cues |
| Glass/opening appearance | Strength of visual evidence for passability |
| Stripe spacing and contrast | Readable orientation cues |
| Camera field of view and placement | Coverage and projected object sizes |
| Vision update interval | Temporal detail and compute cost |
| Reaction delay, if used | An explicit experimental latency setting |

These are controllable environment/model settings, not measured fly parameters.
Choose settings where body control is dependable and occasional decisions remain
imperfect. Preserve unmodified evaluation conditions alongside entertaining demo
settings.

## Other actor inputs

The user explicitly allows accurate current body feedback:

- Joint positions and velocities.
- Body attitude, angular velocity, and useful gravity-relative signals.
- Foot and other relevant contact signals.
- Muscle activation/state, where useful to control.
- Swatter-impact sensory signals derived from actual contact.

Prefer body-relative representations where they improve transfer between room
positions and headings. Exact global room geometry, object category IDs, doorway
coordinates, and open/closed flags are not runtime actor inputs in the visual task.

Current proprioception is distinct from future reference motion. Reference poses
may guide training, but the deployed policy's dependence on them must be resolved
explicitly in the [training plan](training-plan.md).

## Swatter events and gestures

Approach and impact are different events:

| Situation | Intended learned behaviour |
| --- | --- |
| Swatter visible at a distance | Assess, continue, or avoid based on the learned policy |
| Threat approaches | Turn away, accelerate, or take evasive action |
| Actual swatter contact | Recoil and maintain/recover balance |
| Recent hit and stable posture | Optional directed gesture |
| Threat continues | Continue escape; gesture timing may be interrupted |

A contact event can provide body location, direction, and impulse or another
consistent measure of impact strength. A decaying "recent hit" input is a useful
initial memory aid. Later, test whether the neural state can retain that context
without an explicit timer. Neither choice has been implemented.

Train gestures last. Define their trajectories separately, then combine them with
standing and locomotion. Retain the cost of being hit, and evaluate whether the
policy starts seeking impacts to obtain gesture-related reward. Controlled-impact
training episodes can isolate the response before exposing it to free navigation.

A gesture's direction may initially follow the remembered hit direction or visible
swatter. Identifying a separate attacker is an extension if no attacker is modeled.

## Female-fly poster

The poster is an optional distraction. Its attraction is an authored training
objective. The RGB channel must be the source of its appearance; avoid passing a
hidden poster identity or attraction command directly to the policy at runtime.

The earlier visual-gesture-hand idea used cue-specific gestures. The selected room
plan primarily reserves gestures for recent hits; additional poster responses
remain optional.

## Audience presentation

- Render a more realistic human and room from an audience camera.
- Optionally show a small inset containing the actor's exact processed image.
- Retain representative checkpoints with different navigation proficiency.
- Show uninterrupted episodes as well as selected clips when evaluating behaviour.
- Label any neural visualization according to the model quantity being shown.

Audience rendering can run separately from headless training. For a live demo,
measure actual simulation speed; recording offline and playing video smoothly is
not evidence of real-time inference.

The [visualization plan](visualization-plan.md) specifies checkpoint review pages,
selected episodes, synchronized actor-image and diagnostic traces, replay, and the
path to interactive controls. Build the first review output alongside teacher and
student walking tests so progress is observable before presentation is polished.

## What counts as success

- The body walks and runs through physical muscle actions.
- It chooses useful directions from its permitted observations.
- It sometimes escapes unfamiliar simple rooms.
- Swatter approach changes its behaviour, and evasion reduces hits against a
  matched baseline.
- Perceptual difficulty changes mistakes in interpretable ways.
- Later gestures follow real hits while preserving enough balance to continue.

Exact success rates and acceptable mistake frequencies should be chosen after a
baseline exists. The demo does not require perfect navigation or a biological
explanation for every action.
