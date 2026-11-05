# Ideas considered

This document preserves the earlier exploration. The selected project is the
[room-based fly-man](fly-man-design.md); this list is not a commitment to build
every experiment. Historical budget ranges are collected in
[resources](resources.md).

## Original experiment menu

### 1. A human hand with fly appetites

Put the supported human arm at a table. Contact with objects produces simulated
sweet or bitter sensory input. A fly taste circuit influences whether a human
grasp/lift action begins or is inhibited. An amusing variation gives the human
fingers taste receptors.

This is a small sensorimotor integration test: begin with an existing manipulation
controller and a selected circuit. Silence the relevant neural output and compare
the response. Any mapping from fly feeding signals to human grasping is an
engineered interface.

### 2. The groomer

Virtual dust accumulates on a face or arm. Mechanosensory input drives a fly circuit
whose outputs influence human brushing movements. Contact removes dust, reducing
the stimulus and closing the feedback loop.

Train one brushing movement first, then explore competition between dirty body
regions, switching, and stopping. Human movement skills can be learned through
imitation and RL while neural connectivity initially stays fixed.

### 3. A human searching for a banana by smell

Two virtual odor sensors and wind information feed olfactory/navigation circuitry.
Neural output steers a human toward food. Moving odor sources, changing wind, and
misleading sources provide visible challenges.

The cheaper version uses a trained human balance/locomotion controller beneath
speed and turn commands. It is a useful alternate demo, but the selected project
instead emphasizes visual room navigation and learning motor control through the
fly network.

### 4. Fly reflexes in human dodgeball

A growing visual object drives a threat response. The human ducks, raises an arm,
or sidesteps. Start with a supported torso, then introduce standing evasive
movements. Sweep the timing of sensory processing and motor response to explore
the mismatch between a fly-like controller and human inertia.

Useful measures include response latency, collision rate, and falls. This idea
contributed the swatter-avoidance component of the selected design.

### 5. Teach the fly network which cup to choose

The arm selects between odor-labelled objects. Reward one choice, then reverse
the association. A fixed reaching controller makes it easier to isolate learning
in a choice circuit.

A mushroom-body-inspired implementation would require an explicit plasticity
rule in addition to the connectome. Acquisition, reversal, and forgetting are the
interesting outcomes. This is a separate learning experiment, not required for
the room demo.

### 6. One controller, several bodies

Freeze a working fly controller and change arm length, body mass, muscle strength,
or sensor placement. Compare adapting only the interface with adapting neural
parameters as well. A more ambitious version transfers common goals between an
arm task and a walking task.

This could become a research project about transfer and adaptation after the
entertainment demo works. Comparisons need matched training budgets and ordinary
neural-network baselines.

### 7. Fly brain and nerve cord controlling human muscles

Map neural output to human muscle groups, progressively expanding from a supported
limb to standing, stepping, and walking. MaleCNS is an attractive dataset candidate
because it includes the nerve cord. The six-leg/two-leg mechanical mismatch makes
the sensory and motor interfaces central design choices.

The selected project's motor-learning ambition grew from this idea. Existing
motion and teacher controllers should provide a much stronger starting point than
learning all coordination from task reward alone.

## The visual gesture-hand concept

A proposed early demo presented visual cues to a supported human hand:

| Cue | Proposed response |
| --- | --- |
| Swatter | Middle finger |
| Rapidly approaching swatter | Defensive open palm and withdrawal |
| Banana | Beckoning |
| Female-fly image | Finger-heart or suggestive beckoning |
| Male-fly image | Raised fist |

These are authored, learned associations. They are not native meanings supplied by
the connectome. Gesture poses could be fitted with optimization/imitation, followed
by supervised visual association and physical robustness training.

This remains a useful alternate experiment, but **the standalone hand-first plan
was superseded**. The current character avoids visible swatters and gestures after
an actual hit. Gesture learning comes last.

## The chosen room concept

The intended scene is a human looking for a way out of a simple room with windows
and patio doors. It walks toward apparent openings, occasionally misjudges a frame
or tries glass, and runs when a swatter approaches. After being struck it may
recover its balance, gesture toward the attacker, and resume escape.

An optional fly poster can provide a competing attraction. Similar colours for a
poster and swatter may be confused at a distance under the low-resolution visual
pipeline. This is a hypothesis to test, not a required scripted mistake.

Later refinements selected:

- A small RGB policy view with simplified object colours.
- A separate, more realistic audience view.
- Averaging/blur before downsampling, plus slight visual noise.
- Similar appearances for glass and openings.
- Faint horizontal stripes on walls for orientation and motion cues.
- Reliable movement underneath imperfect visual decisions.

The full specification is in [fly-man design](fly-man-design.md).

## Optional extensions after the selected demo

- Multiple retained training checkpoints with different navigation proficiency.
- A viewer inset showing exactly what the actor sees.
- A live neural-activity view, with the modeled quantities labeled accurately.
- Different body proportions and muscle strengths.
- More gesture sequences and context-sensitive timing.
- An odor-guided banana distraction.
- Door-handle or sliding-door manipulation.
- Getting up after a fall, rather than resetting the episode.
- A more detailed fly visual circuit or spiking implementation.

Each extension adds its own training and validation scope. In particular, physical
door operation and getting up are additional motor tasks.
