# Foot-feedback information in the frozen fly graph

The user observed low-clearance recovering feet catching the floor. Existing
saved-state toe/heel measurements are complete. This new read-only analysis asks
whether those measured foot quantities are linearly available at the frozen
graph outputs used by the current motor readout. It does not repeat physics,
change the active longer-credit experiment, or train/select a controller.

Use all eight already audited local-search recordings: unchanged and searched
branches for the two force signs on training starts 761 and 762. Include failed
search cases too. Fit diagnostic ridge coefficients on start 761 only; evaluate
start 762 only, without tuning the ridge. Use pre-fall frames from 1.4 s onward,
ending 0.5 s before a detected fall, sampled every second recording frame.
No development or final-test data enter this analysis.

Targets for each foot are collision-capsule toe clearance, heel clearance, and
toe forward/vertical velocity. Reuse the verified geometry/Jacobian audit;
check trace/telemetry hashes and exact observation timestamps. Use the pinned
80bff… graph, reconstruct its recorded one-row mean commands exactly, and verify
frozen tensors at the end. Search offsets are not part of graph mean commands.
Standardize using fitting rows only, ridge 1e-3, compare physical-unit RMSE and
R² with the fitting-mean predictor. Save per-recording and pooled errors and
actual/predicted series, but no diagnostic decoder weights or motor checkpoint.

This is one held-out starting seed, not general recovery validation. Poor linear
prediction cannot show absent nonlinear information or identify a cause of
failure; good prediction cannot show that an action readout uses the information
correctly. Report these limitations with the result. No architecture change is
authorized by a diagnostic score alone. CPU only, two Torch threads matching
the original recorder, AIRA 1 GiB
host cap and a 300-second bound; no model optimizer, new simulation or GPU work.

The first one-thread attempt stopped at the recorded-mean equality check on
three command values differing by at most 5.96e-8. Its source/specification and
console are preserved. The corrected attempt restores the original two-thread
inference setting and retains the exact equality requirement. No simulation
occurred in the interrupted analysis; this is an arithmetic reproduction check,
not a measured change in physical robustness.

The second attempt reproduced the preceding recordings exactly, then refused
the failed searched case because its simulator resets at 8.82 s, after its
8.62 s physical fall. That whole-recording assertion was stricter than the
declared pre-fall analysis window ending at 8.12 s. V3 admits only this valid
prefix, asserts the invalid event occurs after the fall and cutoff, and records
the event in the report. No invalid-state sample is used and the original window
is unchanged. First and second attempts are preserved. Measured host peaks were
below 526 MiB; V3 uses a 1 GiB reserve and hard cap.
