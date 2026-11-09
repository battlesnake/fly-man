# Prospective physical-feature precision contract — 9 November

The original strict normalized 2e-5 check remains FAILED. Tendon attribution
found a 0.975 micrometre raw maximum; substituting GPU geometry into native
tendon arithmetic reduces RMS error from0.171 to0.051 micrometres. Residual
wrapping/arithmetic error remains; this is not proof of identical algorithms.

For a NEW engineering precision contract, bound each raw actuator length error
by10 micrometres (absolute, no relative allowance) AND each normalized length
error by0.0005. Ten micrometres is 0.05% of the historical length normalization
scale0.02m; the additional feature bound controls smaller scales independently.
This is an explicit engineering approximation budget, not a theoretical float32
error bound or a demonstrated controller-insensitivity result. It supersedes
the length gate only for this new contract. All other observations and mechanics
retain2e-5 absolute/relative tolerance; command fields and integration state must
be exact. Check raw lengths before clipping can conceal an error.

Prospective validation: ALL seven archived TRAIN_IDS clips, fractions
0.10/0.35/0.60/0.85 at rate1, activation0.1;28 states. These are distinct from
the three diagnostic states. They are existing fitting-reference kinematics,
not physically qualified states or new labels. No teacher/inference/integration/
optimizer or final-test access. Do not change samples or budget after seeing
results; failure requires audit. Original failed artifacts stay unchanged.

Run scripts.qualify_warp_feature_precision once, night-only runtime --gpu with
NVML tracing. CPU3GiB/VRAM2GiB;180worker/210AIRA/600absolute seconds including
queue. Torch0.5GB/Warp1GB allocators, unchanged whole-device7/8GBwatchdog/cap.
Source hashes declared before launch. New exclusive artifacts. This may qualify
features for bounded collector engineering, never PPO production or daytime GPU.
