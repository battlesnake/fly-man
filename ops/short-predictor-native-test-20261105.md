# Native intervention test of the frozen 200 ms predictor

The fixed 20,000-iteration predictor passed its offline held-out gates. Median
heel errors are 6.44/7.68/8.89 mm for calm/noisy/pulse-onset strata; those results
do not establish action causality. Keep that model, its data and gates unchanged.

This separate diagnostic makes no controller or predictor updates. It uses the
eight existing predictor-validation episodes (seeds 24, 25, 32 across families),
at indices 25, 65, 85, 140: 32 complete native initial states. Each recorded
200 ms window ends before its first fall. These are controller-training sources;
no controller development or final-test start is opened. Their future recorded
commands are privileged diagnostic inputs, not an implementable feedback policy.

Four fixed proposals per state: the recorded sequence and three alternatives.
Draw two 138-component Rademacher directions using NumPy seed 56105, shared
across all states. Alternatives are +direction0, -direction0, +direction1,
each with excitation amplitude .05 multiplied by sin(pi*(k+.5)/10), k=0..9.
Clip to the existing action transform's reachable excitation range
sigmoid(-7.5)..sigmoid(2.5), then expand the qualified muscle groups. External
force/body sequences are identical in all proposals. No pose writes after reset,
root help, feedback actor or online teacher calls. No model-selected action search.

Predict all outcomes before native candidate execution. Restore full integration
state including warm starts; first replay all 32 recorded sequences and require
qpos/qvel/act agreement at every control step (absolute tolerance 1e-10, zero
relative tolerance). Repeat one index65 baseline from each family to verify
snapshot/diagnostic nonmutation and exact repeatability. Stop and preserve an
engineering failure if parity fails, before modified commands. Reuse these 32
baselines in the final comparison, never recollect them. Total1320 native control
decisions:320 baselines +40 repeat checks +960 modified-command decisions.

Native2ms substeps, controls held20ms. Preserve force timing, integration states,
applied commands, current heel/toe geometry and aligned COM/momentum telemetry.
Last-solver foot loads have their explicit2ms-earlier timestamp; do not relabel
heel position as support. Record physical fall flags and refuse warning/nonfinite/
extreme-velocity failures with fault state. The diagnostic horizon is200ms;
it does not establish later recovery or a load-bearing extra step. No long-run
or full-fall video is claimed by these short-window plots.

Prerequisites: frozen endpoint/review/source/data hashes; no completed native
result yet. Freeze this script/spec hash before the actual bounded run. CPU2GiB,
one thread, runtime300/outer330/AIRA360s, noCUDA. No optimizer/actor update.

Prospective gates, all required for this LIMITED native-intervention admission:

- Zero invalids/falls in the diagnostic windows and all baseline/repeat checks.
- Every available calm/motor-noise/pulse-onset stratum across128 proposals:
  median heel error <=2cm/root velocity <=.2m/s; p90 <=6cm/.5m/s.
- Paired intervention differences versus each state's recorded baseline must
  beat a zero-effect forecast: median normalized effect-error ratio <=.8.
  Scale six heel components by .02m and three velocity components by .2m/s;
  ratio is norm(predicted effect-actual effect)/max(norm(actual effect),1e-8).
  Report tiny-effect counts explicitly; this is not overall trajectory error.
- Spearman correlation >=.6 between predicted and actual improvement in the
  narrow scalar objective J=||root_velocity-[1,0,0]||² across96 alternatives.
  At least10 predictions must improve J by >1e-4(m/s)²; >=70% of these must
  improve native J by the same minimum. This objective measures root velocity,
  NOT whole-body balance, feasible support or sustained walking.

Report every case/stratum, tails, model spread, actual action effects, and contact
timing/clearance with censoring. No contact head exists, so contact F1/touchdown
forecast gates from the broader research proposal remain untested. Even a pass
here does not authorize policy gradients or qualify recovery; it is evidence for
a separately declared next model experiment. A failure is not fixed by tuning
this endpoint or selecting an intermediate. Learned deployed motor commands
must still go through the fly graph. Preserve both retained pins and final tests.

Root artifacts/dynamics/short-predictor-native-20261105. Entry
scripts.test_short_predictor_native. Review/plots use only its saved outputs.
