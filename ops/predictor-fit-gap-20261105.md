# Frozen predictor fitting/generalization audit

The explicit-foot endpoint completed 20,000 ensemble iterations and failed the
unchanged native gates: heel medians 2.80–6.81 cm, action ranking .612 and 40/60
confirmed improvements. Its offline gates pass. Do not resume or promote it.

Run one analysis-only pass of this frozen endpoint on its 8031 fitting rows.
Report original-sequence and intervention error separately, and intervention
amplitudes .01/.025/.05 separately. Compare with already saved offline/native
predictions; do not repeat those predictions or native physics. Record per-seed
errors and prediction arrays, source/checkpoint hashes and parameter immutability.
No optimizer update, action selection, label collection or controller is allowed.

Purpose: distinguish fitting error from errors on unseen episodes/directions
before another method is declared. The .05 fitting/validation comparison controls
nominal amplitude, but states, directions and clipping still differ. A gap does
not uniquely identify a cause or justify weakening a gate. No new test starts.
CPU2GiB, one Torch/BLAS thread, noCUDA; runtime180/outer210/AIRA240 seconds.
Root artifacts/dynamics/foot-predictor-20261105/fit-gap. Inspect the plot and keep
all failed predictors, motor pins and final tests unchanged.
