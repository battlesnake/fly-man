# Completed-endpoint fitting audit — declared 5 November, 02:17

After the correction-weighted endpoint's physical review completes, measure
whether the sampling change actually reduced first-takeover action errors and
whether it traded away ordinary walking accuracy. This cannot replace or alter
the declared physical gate. Only the fixed completed endpoint may be read; no
intermediate or failed-training actor, optimizer, teacher call or native step.

Run `scripts.audit_weighted_feedback` after `scripts.review_weighted_feedback`.
The script uses the already implemented frozen metric function and the same four
training datasets: original teacher rows, all correction rows, first takeover
rows and later teacher rows. It reuses the previous endpoint's saved measurements
instead of rerunning that audit. Check actor tensors and all input hashes unchanged.
No new data or final-test starts. Output:
`artifacts/verification/weighted-feedback-fit-error-20261105/report.json`.

CPU only, one thread, 1 GiB AIRA cap based on the earlier audit's 699,660 KiB peak;
one actor rather than two sequential actors. Runtime/outer/AIRA bounds 180/210/240
seconds with --overnight. The actual peak remains to be measured. Do not overlap
the active physical review. Save failures without changing a physical criterion.

If label error improves but walking fails, do not infer that more weight alone
will work. Investigate state coverage and graph approximation separately before
declaring another fit. No subsequent learning method is selected by this audit
specification. The current physical outcome is still pending at declaration.
