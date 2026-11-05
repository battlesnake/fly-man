# Diagnostic of searched-command representation

The fixed teaching endpoint is rejected and must not be resumed. It also fails
the qualified recovery criterion on all three admitted teaching cases. Before a
new learning method, compare fit errors on the immutable training archive.

Compute the frozen parent's 512 graph-output features and original pre-tanh
signals with the exact graph. Measure the completed fit's residual on each
source, and the fraction of required changes concentrated near tanh saturation.
Fit two **unselectable diagnostic regressions**, with the same features and
fixed normalized ridge penalty 1e-4: (a) a linear bounded additive command
correction after tanh, and (b) a linear correction to the pre-tanh signal, using
inverse-tanh targets clipped at 1−1e-6. The latter optimizes logit error, unlike
the completed fit's command MSE; this is not a controlled optimizer comparison.
Report actual bounded command errors for all methods. Different fitting error
alone cannot select a controller or establish physical improvement.

Each of four data families has equal total weight. Repeat the diagnostic with
case 2 excluded from the intervention/coast fit, reporting its error separately
to expose dependence on the second training start. All other archives remain
training-only. This is not a new final test, no physical evaluation, no saved
controller, and no tuning of the declared ridge penalty. Verify numeric residuals,
feature parity and source hashes, and preserve conditioning/error evidence.

Bounded CPU job, two math threads, AIRA 3 GiB host cap and 300 s runtime. The
outcome will guide a separately declared hypothesis; neither diagnostic matrix
may become a deployed or selected policy.
