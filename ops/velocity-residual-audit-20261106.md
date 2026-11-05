# Fitting-target audit for a kinematic velocity residual

The transition-weighted predictor a07392ec is complete and rejected: load-onset
F1 improves .645→.717, but post-pulse heel median3.26cm/p90 7.89cm and load-state
scores still fail. Its complete review and six plots are preserved. Do not
resume that model, choose intermediates, repeat its review, or relax gates.

A different hypothesis is to remove a known kinematic trend from physical
regression targets. For each foot, define b(h)=h*v_heel(0), h=.02,.04,...,.20s,
using the already qualified WORLD-frame calcn-body linear velocity. Learn the
remaining displacement delta_heel(h)-b(h); reconstruct b+residual at inference.
The root-velocity-change baseline is zero, so those three targets stay unchanged.
This is a proposed target parameterization, not new sensing, contact support,
constant-velocity control or a statement that the body really moves ballistically.
No fitted coefficient or threshold is tuned in this audit.

Research motivation: Sanchez-Gonzalez et al., ICML2020, separates learned dynamics
information from a fixed integration update. Its particle-model results do not
establish this muscle-body residual hypothesis or authorize a graph-simulator
replacement. Here only the algebraic current-velocity trend is being audited.
[Primary paper, section3.1](https://proceedings.mlr.press/v119/sanchez-gonzalez20a/sanchez-gonzalez20a.pdf).

Use ONLY the existing fitting caches: foot-features fit8031 rows, direction-data
2286 additional raw inputs, state-sequence-data1536 additional inputs/targets,
and sequence-data10317 ten-horizon targets. Existing feature qualification already
verified calcn origins against target heels, Jacobian velocities, translation
and quaternion sign; reuse it, no forward solves or integration. Right/left heel
world velocities occupy foot-feature columns6:9 and20:23. Exact row orders/hashes
must match reports. Do not load validation inputs, model weights or predictions.

Predeclare support for a separate fresh residual-target fit only if the summed
centered variance of six heel residual components, over all ten horizons under
the existing50%original/50%intervention mixture, is <=80% of displacement-target
variance AND neither family's centered variance increases. Check algebraic target
reconstruction within1e-7m and unchanged root targets. Report each family,
component and horizons20/100/200ms, including uncentered RMS and baseline errors.
Do not confuse lower target variance with learned accuracy or physical recovery.
Failure means do not launch this proposed residual fit. Existing forecast/load
acceptance gates remain mandatory for any future independently declared learner.

Save report, small summary arrays and a plot under
artifacts/verification/velocity-residual-20261106. NumPy/Matplotlib only, no Torch,
MuJoCo, actor, optimizer, inference, label collection or physics. CPU512MiB,
runtime120/outer150/AIRA180s, one BLAS thread. Prefix heavy work with AIRA;
scratch under/home/mark/tmp. Preserve all earlier artifacts/pins/final tests.
