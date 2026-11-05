# Research and available components

Research recorded: **2026-10-25**. This is a source review, not a reproduction or
benchmark. Repository links generally refer to the versions visible during the
conversation; pin revisions before implementation.

## Connectome datasets

The phrase "Google's fruit-fly connectome" can refer to different releases.

| Resource | What the reviewed sources establish | Implication for this project |
| --- | --- | --- |
| MaleCNS | Google's September 2026 announcement describes over 166,000 neurons and 125 million synapses, including the brain and ventral nerve cord. | Attractive for experiments involving sensory-to-motor pathways across the nervous system. |
| FlyWire adult female brain | The 2024 reconstruction describes 139,255 neurons and 54.5 million synapses. A companion analysis represents it as approximately 15.1 million weighted neuron-to-neuron edges. | Existing runnable neural models and FlyGM provide a more direct starting point. |

Sources: [Google's MaleCNS announcement](https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/),
[FlyWire reconstruction](https://www.nature.com/articles/s41586-024-07558-y),
[FlyWire annotations and graph](https://www.nature.com/articles/s41586-024-07686-5).

The MaleCNS project records v1.0 availability in June 2026 and publication in
September 2026. This is a collaborative resource involving Janelia, Cambridge,
MRC LMB, and Google. [Project and release history](https://male-cns.janelia.org/)

### Data we actually need

MaleCNS offers a 1.1 GB connection-weight table, a 13 MB annotation table, and a
42 MB neuron neurotransmitter-prediction table. These are useful starting assets
for a point-neuron or graph model. The weight table includes segments beyond the
final selected neuron set, so filtering and identifier checks are necessary.
Full electron-microscopy volumes are unnecessary for the proposed control task.
[Downloads](https://male-cns.janelia.org/download/)

Keep these quantities distinct:

- Individual anatomical synapses.
- Aggregated directed edges between neuron pairs.
- Parameters introduced by the chosen neural model.
- Runtime neural state and saved training activations.

A compact connectivity file does not imply cheap recurrent training. Likewise,
aggregating several synapses into one weighted edge does not mean the underlying
dataset contains fewer anatomical synapses.

## Existing fly models

### Shiu computational brain model

The original implementation uses leaky integrate-and-fire dynamics in Brian2 and
supports neuron activation and silencing. The repository defaults to FlyWire v630
and documents switching to the included v783 data. Its neuron dynamics and sensory
stimulation are modeling choices in addition to the measured wiring. It is useful
for validating data import and reproducing a small published sensory-to-output
experiment before changing the model.

Sources: [code](https://github.com/philshiu/Drosophila_brain_model),
[paper](https://www.nature.com/articles/s41586-024-07763-9).

An engineering fork supplies multiple CPU/GPU backends and comparison tooling.
It is a candidate implementation reference, not evidence of the speed of our
combined system. [Eon brain-model repository](https://github.com/eonsystemspbc/fly-brain)

### FlyGM: particularly relevant training precedent

The June 2026 revision of FlyGM describes a controller built from the FlyWire graph
for a simulated fly. It uses a fixed synaptic aggregation operator with learned
neural descriptors/update functions and learned input/output mappings. Training
starts by imitating an existing MLP controller's action distributions, followed by
PPO refinement. The paper reports walking, turning, and flight experiments on
A100 80 GB systems.

This is a learned graph computation using anatomical wiring. It does not validate
human muscle control or reproduce every biological neuron property. The project
page still advertised **"Code coming soon"** when checked. We should budget for
reimplementation until usable code is available.

Sources: [paper v3, including implementation details](https://arxiv.org/html/2602.17997v3),
[project page](https://lnsgroup.cc/research/FlyGM/).

### Flyvis

Flyvis provides the official PyTorch implementation and pretrained models for
connectome-constrained visual-motion processing. The published model covers 64
visual cell types and was optimized for optic flow. It offers a useful reference
for spatial input mapping and motion-sensitive computation. It does not supply
the learned meanings of our swatter/poster colours. Mapping our RGB image into a
whole-brain controller would still require an interface.

Sources: [code](https://github.com/TuragaLab/flyvis),
[pretrained-model instructions](https://turagalab.github.io/flyvis/install/),
[paper](https://www.nature.com/articles/s41586-024-07939-3).

### Existing embodiment work

Eon's technical account describes a closed sensory/brain/body loop using selected
descending outputs and existing movement controllers. It also identifies
limitations: some visual activity had little influence on its demonstrated
behaviour, and only a subset of the motor hierarchy was implemented. This is a
useful integration precedent; our human locomotion goal requires additional work.
[Technical account](https://eon.systems/updates/embodied-brain-emulation)

The Digital Sphinx work connects a worm network to a simulated fly through a
learned motor decoder and motion imitation. It demonstrates the engineering
possibility of combining very different brain/body models, while emphasizing that
successful movement alone does not establish biological fidelity. This matters
when describing what our entertainment demo demonstrates.
[Reviewed preprint and methods](https://elifesciences.org/reviewed-preprints/111516)

## Human body and existing control code

### MS-Human-700

The repository provides MuJoCo XML and assets for three scales:

| Variant | Repository description |
| --- | --- |
| Full body | 700 muscle actuators; joints constrained to 85 for control stability |
| Locomotion | 100 muscles and 36 joints; simplified upper body |
| Manipulation | Detailed right arm/hand, 81 muscles and 42 joints |

The smaller locomotion variant is a candidate for the first motor-learning test.
The full body is the intended eventual platform for locomotion with arm gestures.
[Model repository](https://github.com/LNSGroup/MS-Human-700)

The manipulation XML includes a supported body and a table. The hand has separate
finger joints; the reviewed equality file does not tie every finger into a shared
grasp. Individual gestures therefore appear feasible, but reachable poses and
muscle controllability have not been tested.
[Manipulation model](https://github.com/LNSGroup/MS-Human-700/blob/main/MS-Human-700-Manipulation.xml),
[right-hand structure](https://github.com/LNSGroup/MS-Human-700/blob/main/Body_Manipulation/Body_Arm_Hand_r.xml),
[constraints](https://github.com/LNSGroup/MS-Human-700/blob/main/Equality/Equality_Upperbody_r.xml).

### msgym and checkpoints

The companion package provides Gymnasium environments for full-body locomotion,
legs locomotion, and manipulation, with DynSyn-SAC training scripts. The reviewed
release lists `LocomotionFull.zip`, `LocomotionLegs.zip`, and `Manipulation.zip`.
These are candidates for teacher controllers and baseline reproduction.

Sources: [msgym](https://github.com/LNSGroup/msgym),
[release](https://github.com/LNSGroup/msgym/releases/tag/Checkpoints),
[release asset listing](https://github.com/LNSGroup/msgym/releases/expanded_assets/Checkpoints).

The full-body example configuration specifies 64 environments and 50 million
training steps. These are configuration values, not a measured training-time
estimate for our machine or our proposed policy.
[Configuration](https://github.com/LNSGroup/msgym/blob/main/DynSyn-SAC/configs/locomotionFull.json)

### Important findings from the locomotion source

The current full-body environment:

- Loads `walking_gait.npz` by default and accepts other trajectories.
- Includes current body state, current reference pose, and five future reference
  poses in the policy observation.
- Rewards pose/body tracking and reference pelvis position.
- Defines its healthy condition using deviation from the reference joint pose.
- Provides a separate kinematic playback mode that directly sets the pose.

Consequently, a trained reference tracker needs adaptation before free navigation.
Turning, escaping a collision, or gesturing should not end an episode merely for
departing from a fixed reference. Future reference inputs also need a defined role
in the deployed controller. Kinematic playback is a data-viewing aid and cannot
serve as evidence of learned physical control.

Source: [full-body environment](https://github.com/LNSGroup/msgym/blob/main/msgym/envs/locomotionFull_v1.py).

The trajectory loader expects pose/body arrays and timing/gait metadata. Adding
motion requires retargeting and format validation; a video of a running model is
not a ready-to-load training trajectory.
[Trajectory loader](https://github.com/LNSGroup/msgym/blob/main/msgym/envs/imitation_trajectory.py)

### Walking versus running availability

Only `walking_gait.npz` appeared in the public motion-data directory reviewed.
QFlex demonstrates a running task based on CMU motion-capture subject 2, trial 3.
We have not verified a bundled running trajectory or a dedicated released running
checkpoint. Obtaining and retargeting the source motion is a concrete work item.

Sources: [motion directory](https://github.com/LNSGroup/msgym/tree/main/msgym/motion_data),
[QFlex task definitions](https://arxiv.org/html/2601.19707v1#A2.SS2),
[CMU motion database](https://mocap.cs.cmu.edu/).

## Reusable training methods

| Method | Why it matters here | Primary reference |
| --- | --- | --- |
| Reference-motion imitation with RL | Dense feedback for learning physically valid movement from pose sequences | [DeepMimic](https://xbpeng.github.io/projects/DeepMimic/index.html) |
| Muscle synergies | A candidate way to reduce the difficulty of choosing many coordinated muscle activations | [DynSyn](https://arxiv.org/html/2407.11472v1) |
| Motion prior | Allows movement to resemble the reference dataset while adapting timing and behaviour to a task | [AMP](https://xbpeng.github.io/projects/AMP/index.html) |
| Controller distillation followed by RL | A candidate initialization route for the fly policy | FlyGM above |
| Teacher/student learning | Uses richer supervision during training, with a defined set of observations at runtime | [Learn to Teach](https://arxiv.org/abs/2402.06783) |

These methods reduce algorithm invention. Their combination with a large fly graph,
human muscle dynamics, and our visual task still requires implementation and
experimentation.

## Simulation and scaling

MuJoCo's accelerator documentation lists support for muscle dynamics and tendon
wrapping, including MJX-Warp. This makes GPU physics a candidate for larger runs.
The selected XML, collision setup, solver, rendering path, and environment logic
still need compatibility and throughput checks. Accelerated physics does not
automatically accelerate the neural graph or the Python training loop.
[MuJoCo accelerator feature support](https://mujoco.readthedocs.io/en/stable/mjx.html#feature-parity)

## Limits of the evidence

- No reviewed work demonstrates this exact fly-network/MS-Human room agent.
- Published fly-body control does not establish human-body transfer.
- A graph's anatomy does not specify complete neural dynamics, plasticity, sensory
  encoding, or the mapping to human muscles.
- Successful imitation does not imply that real fly biology caused a particular
  gesture, visual confusion, or navigation error.
- Neither real-time inference nor training throughput has been measured here.
- Code availability, file formats, model versions, and checkpoint compatibility
  must be rechecked at implementation time.

The proposed tests and resource estimates are in [training](training-plan.md) and
[resources](resources.md).
