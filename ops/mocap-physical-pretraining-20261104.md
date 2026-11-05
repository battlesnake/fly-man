# Seven-motion physical pretraining, version 1

This is a separate method, not a continuation of either rejected clock-free
walking actor. Start from the qualified untrained physical-input initializer
dc2af275…; both retained controller pins stay unchanged. All 700 commands
continue through the fly graph. No development clip enters learning.

Train seven screened references: walk, side_left, side_right, basketball,
dance_steps, jab_right and stance. Exclude crouch/run/left-jab failed retargets.
Every training reset samples a clip uniformly, source phase and rate uniformly
in 0.9–1.1. Mocap initial states are reset states, not motion playback: during
each episode only muscles, gravity and native contacts advance the body.
No root assistance, pose overwrite, inverse-dynamics oracle or online teacher.

Version the actor to include desired rate as an additional command. Input:
2,286 physical values, 12 skill slots, two desired velocity values, one rate.
No target pose, phase or clock. A privileged critic may see target joint state
and phase; reference tracking rewards are confined to this pretraining stage.
Future task/recovery continuation must explicitly disable these rewards and
teacher losses. This pilot alone does not establish arbitrary skill transitions.

Use a frozen, physically floored normalizer and qualify clipping against the
seven training references. Re-express saved walking observations in this same
normalizer. The initial supervised warm-up is fixed at 4,096 updates, followed
by 65,536 optimized native PPO decisions. This smaller first endpoint measures
whether the method learns any useful tracking before committing millions of
steps. Neither warm-up nor PPO intermediates are selectable controllers.
Encoder and all 138 grouped readouts train; node parameters stay frozen.

Reference reward combines joint/velocity tracking, pelvis-relative markers,
root velocity and pelvis height; penalize excitation and falls. Use raw 138-D
Gaussian samples for likelihoods, then fixed clipping/group expansion/sigmoid.
PPO: rollout 512, batch 128, three epochs, actor 3e-5, critic 3e-4,
gamma .99/lambda .95, fixed std .04, clipping .2 and gradient bound 1.
A small offline walking action anchor operates only during pretraining.
Critic inputs and source phases never enter the deployed actor.

Before production: actual native resets/rate checks, raw likelihood/terminal
checks, graph-path independence and real optimizer/RNG resume qualification.
Save and discard engineering actors. Bound each CPU job under AIRA (2 GiB,
two threads, runtime deadline). At most three invalid numerical episodes,
strictly counted; stop on any solver/overflow warning. Ordinary deadline may
continue the same fixed endpoint with saved optimizers/RNG and fresh episodes;
failure cannot resume. Record fresh-episode semantics and unoptimized decisions.

Evaluate the fixed endpoint against its untrained initializer on all seven
clips, rates .93/1.07, phase zero, plus the four held-out clips as diagnostic
generalization (their unseen commands are not trained). Save complete falls.
Admission requires no invalid physics, at least 12/14 complete training-clip
performances, median pelvis-relative marker RMS below 15 cm, and improvement
over initialization. This is an initial short-clip skill gate, not the retained
walking/recovery promotion gate. Long-horizon walking and push gates remain
mandatory before using it for the game. Do not relabel surviving crouches or
stationary bodies as executing a requested motion.
