# Motion libraries and the first multi-motion curriculum

The user authorized sourcing free motion capture, retargeting it to MS-Human-700,
and training normal, sport, dance and martial-arts movements at varying speeds
on 4 November 2026. The target remains learned physical muscle control through
the fly graph, followed by reference-free task/recovery training.

## Sources checked against their publishers

| Library | Useful coverage and format | Published reuse terms | Current choice |
| --- | --- | --- | --- |
| [ACCAD Open Motion Project](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) | Everyday actions, walking/running, gestures, martial-arts kicks/punches/stances/turns; BVH and marker data | CC BY 3.0; credit ACCAD/The Ohio State University and indicate retargeting | First source; three BVH archives total about 15.7 MB compressed |
| [CMU Graphics Lab](http://mocap.cs.cmu.edu/) | Broad normal/sport/dance/martial arts; original ASF/AMC and C3D | Free use including incorporation in commercial products; do not resell the motion data itself, even converted; retain attribution | Selected clips, not a crawl/bulk archive |
| [100STYLE](https://www.ianxmason.com/100style/) | Forward/backward/sideways walk/run, idle and transitions across styles; 60 Hz BVH | CC BY 4.0; credit Ian Mason and coauthors | Useful follow-on diversity; not a general sports/dance library |
| [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt) | Mixed locomotion and themed actions | CC BY-NC-ND 4.0 | Not selected for this shareable retargeted library |

CMU's official resource page points to Bruce Hahne's cgspeed BVH conversion.
Selected converted clips are obtainable individually from the
[cmubvh mirror](https://github.com/Shriinivas/cmubvh), pinned to commit
`3bc9c75c481ac6e622f3c378369b293d8de9be45`. Retain the conversion README and
original CMU terms, source filenames and hashes. A mirror does not replace
upstream terms. CMU warns that fingers/thumbs were not captured and toe/hand
channels can be noisy; treat missing articulation as underdetermined.

ACCAD attribution: “Open Motion Project, ACCAD/The Ohio State University,
CC BY 3.0. Retargeted and retimed for the Human Fly project.” CMU requests:
“The data used in this project was obtained from mocap.cs.cmu.edu. The database
was created with funding from NSF EIA-0196217.” Credit Bruce Hahne/cgspeed for
the BVH conversion. Retain these credits in manifests and derived exports.

The official 100STYLE [Zenodo record](https://zenodo.org/records/8127870) lists
1.5 GB raw BVH and 14.8 GB processed data. Neither full download is needed for
the first curriculum. The site provides frame cuts to remove T-poses and lead-in/
lead-out; trimming and skeleton calibration must precede training.

## Concrete preparation and curriculum

`scripts.fetch_mocap_sources` saves source/terms pages, three ACCAD archives and
four selected CMU clips under `/home/mark/tmp/human-fly/mocap-20261104`.
Durable provenance is `artifacts/mocap/source-manifest-20261104.json`.
Archive paths are flattened with collision checks and decompression limits;
every extracted BVH receives a hash. Do not treat a queued fetch as downloaded.

Initial CMU selections are 05_11 (sideways dance steps/pirouette), 05_12 (raised
arms and upper-body dance rotation), 06_01 (basketball subject), and 12_01
(tai-chi subject). Verify exact clip content and physical retarget quality before
admitting any segment. ACCAD filenames and inventory will guide selection of
normal walking/turning, sport/exercise and martial-arts footwork/stances/strikes.
Object interactions need the object simulated or an explicitly labelled
object-free arm/footwork segment; do not call mimed ball handling a physical
ball skill. Preserve all four requested categories in the candidate inventory.

Start with short contiguous segments, with source-clip-level train/development
separation before fitting. Randomize speed continuously over **0.9–1.1×** for
the initial curriculum; record the seed and rate. Hold the rate constant within
a short segment at first, and later qualify smoothly changing rates. Derivatives
must obey the time warp: velocities scale with rate, accelerations with rate
squared for constant rate. A time warp preserves a pose path, not dynamic
feasibility, especially for flight. Do not independently scramble frame timing
or pretend that slower/faster animation proves physical execution.

## Retargeting and admission

`human_fly.mocap` parses BVH channel order, reconstructs skeleton kinematics and
uses quaternion interpolation. `human_fly.retarget` eliminates polynomial
dependent joints using MuJoCo reference offsets, optimizes weighted body markers
with an analytic chain-rule Jacobian, applies joint bounds and penalizes foot
floor penetration. It is **kinematic preparation**, not an actor or teacher.
Its parser/time-warp/IK tests must pass before batch retargeting; code written
is not a measured pass. Missing twist/hand detail needs explicit regularization,
not invented mocap labels. Native anatomical mapping, contact constraints,
temporal continuity and a comparison viewer remain required.

The solver follows the pinned model's joint equalities, whose polynomial
reference-offset semantics are documented by
[MuJoCo](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-joint).
Do not independently optimize coupled shoulder/knee coordinates or rely on the
dynamics solver to repair inconsistent kinematic targets afterward.

For every selected motion save original markers, retargeted markers/poses,
per-frame residuals, limits, foot clearance/contact estimates and playback rate.
Inspect side-by-side kinematic previews before physical tracking. Name those
previews as retargeted references, never trained performances. Qualify physical
execution using muscle actuators, including failures and complete falls.

## Learning and resource boundaries

The next policy must use actual body state, task/skill commands and contact
feedback, with no online teacher phase/reference fields or cyclic coordinate
wrapping. Reference-based pretraining rewards may teach the initial repertoire;
end teacher losses at a declared stage before task-only disturbance learning.
The learned motor interface needs enough authority beyond the old eight bounded
corrections. A newly versioned graph policy and normalization require actual
optimizer/reset/resume qualification and fixed-endpoint physical review.

No pretrained physical muscle controller exists here for these clips yet.
Retargeting cannot replace that training. Estimate throughput after qualification;
do not reuse a different algorithm's sample rate as a measured multi-skill rate.
Keep each experiment bounded, preserve both retained pins and final tests, and
use AIRA scopes. Daytime GPU jobs need synchronized 5 ms work / 10 ms pauses,
aggregate project VRAM below 10 GB; overnight jobs retain the 8 GB limit.
Record shared-admission delays separately from execution time. No paid compute.


## Measured preparation on 4 November

303 source BVHs are downloaded and content-hashed. The first14-clip inventory
is `configs/mocap-curriculum-v1.json`, separated by source clip before fitting
into10 training and4 development candidates. Ten training candidates do not
mean ten learned skills. The first orientation-aware pass completed940
frames in44.5s CPU scope time, peak586,960KiB;11/14 pass its kinematic gate. Run/crouch violate dependent-joint
limits, and left jab exceeds the15cm maximum marker threshold. A separate hard
polynomial-domain constraint passed nine tests; the crouch/run retry respects
limits but raises maximum marker error to45.03/25.83cm. Both stay excluded.

All42 actual derivative checks pass across .9/1/1.1 speed multipliers, including
second-derivative terms for coupled joints. The initial training range remains
continuous Uniform(.9,1.1), while .93/1.07 are declared development rates. These
are implemented kinematic time warps, not physically learned speed variation.

The original pose-only references leave the feet floating. A per-frame inverse-
root-force height correction was tried and rejected: it introduces large residual
forces/torques and up to2.9cm penetration. The orientation-aware version instead
uses one ground offset per clip, preserving vertical derivatives and flight.
Mocap can still be a soft training target even when inverse dynamics is not
exactly feasible; it must not be converted into supposedly correct muscle labels
or fictitious root assistance. Actual tracking in native dynamics is the test.

## Additional muscle-control methods checked

[MuscleMimic](https://github.com/amathislab/musclemimic) provides muscle-actuated
imitation, retargeting and models, but uses a416-muscle body rather than ours.
Its [paper](https://arxiv.org/html/2603.25544v1) benchmarks large parallel runs on
an80GB H100. That does not establish training time on our capped5080. Its
[retargeted data](https://huggingface.co/datasets/amathislab/musclemimic-retargeted)
is AMASS-derived, gated and restricted to permitted noncommercial research; it
is not a substitute for the public reusable BVHs selected here.

[Muscle-supermimic](https://github.com/kaibohex/muscle-supermimic) is especially
relevant: it includes MS-Human-700 retargeting and muscle world-model training.
Pinned source commit d73bbcb866da83bef186a730547ab09ecb96bd3d, hashes/license in
`artifacts/mocap/method-source-manifest-20261104.json`. Its default MS-Human run
locks hands (694 muscles), changes the root representation, and targets4096
environments on a32GB card. It is not our qualified700-muscle fly-graph actor.
The inspectable retargeter transfers shared anatomical joints, fits torso/wrist
rotations and uses one grounding offset per clip. Our BVH orientation fitting is
independently implemented; no third-party source is copied into the controller.
Do not silently swap rigs, use gated motion files or claim its performance here.

A future reduced world-model experiment could adapt its training ideas while
keeping motor commands through the fly graph. That requires a fresh measured
VRAM/throughput/pacing qualification; its default settings are unauthorized by
our memory limits. Existing Warp preparation remains available, but neither this
world-model algorithm is implemented here. A separate native multi-motion PPO
path is now implemented under `ops/mocap-physical-pretraining-20261104.md`;
consult progress for its actual qualification/training status. It is not a
qualified repertoire merely because the code exists.
