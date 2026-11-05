# Current-reference force and activation audit

The completed quaternion pilot (65,536 decisions) is rejected:0/14 motions
complete; median marker RMS32.81cm versus29.70cm initially. All32 review trials
remain finite. Do not resume the actor or select an intermediate.

Before another fit, inspect the **current seven oriented/quaternion training
references**, rather than repeating the earlier four pose-only reference audit.
Hypothesis: retargeted poses/velocities and uniform activation.15 are not enough
to initialize dynamically consistent muscle motion; current grouped actuation
may further restrict required forces. This is not established by training loss.

Fixed diagnostic: seven training clips at phase fractions.237/.487/.713, rate1.
Use native inverse dynamics and rate-consistent numerical acceleration to measure
the root force/torque that muscles cannot supply. Eliminate child-joint equality
coordinates. Fit bounded activations both with all700 muscles and with the
actual138 tied groups; measure torque residuals, without applying root/joint
assistance. Verify the muscle-force affine map against native actuation.
These are instantaneous diagnostic fits, not valid action labels or a controller.

For each grouped fit, compare two matched.30s native holds of the same fitted
excitation: initial activation.15 versus the fitted activation. Preserve poses,
velocities, commands, root state and target errors at.02/.10/.30s. No policy
calls, learning or actor selection. The fit may fail to support the root or
follow the motion; retain every failure. Do not admit labels based on low torque
residual, a briefly upright body, or a per-frame inverse solution.

Use the existing reference/model hashes. No pose/velocity writes during steps;
activation writes happen only at reset. All probes CPU-only under2GiB AIRA,
bounded300s. Stop on native warnings/nonfinite/excessive speed and retain finite
prefixes. Original controllers, failed actors and final tests stay unchanged.

MuJoCo documents affine actuator force generation and inverse dynamics as the
required external-plus-actuation force, which motivates the feasibility check:
[official computation reference](https://mujoco.readthedocs.io/en/stable/computation/).
This does not license silently replacing the learned fly controller with an
inverse-dynamics controller.

The larger learning context also matters. DeepMimic explicitly identifies its
fixed phase as a limitation on adaptive recovery; MuscleMimic supplies future
target configurations to its tracker and reports far larger sample budgets.
Our phase-free skill actor with65k decisions is an exploratory pilot, not a
reproduction or evidence that these motions are unlearnable.
[DeepMimic](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf),
[MuscleMimic](https://arxiv.org/html/2603.25544v1).
