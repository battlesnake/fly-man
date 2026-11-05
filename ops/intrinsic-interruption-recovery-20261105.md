# Resume after supervisor termination — 5 November, daytime

At11:09 Tallinn after the user's explicit reboot/resume request, both AIRA owned
lists are empty, no compute GPU processes are reported, and the old transient
completion watcher is gone. The durable nightly timers are still enabled.
The intrinsic fit's console records supervisor SIGTERM after16m45s, with its
last logged update7168 at about04:15. Its runtime has no finish record and no
result.json/failure.json exists. This was not a normal deadline or a completed
experiment. Today's reboot happened hours later; the signal's cause is unknown.

Preserve the entire interrupted segment. The latest atomic checkpoint is chosen
by update number, not label error or physical performance: checkpoint-007168.pt.
No intermediate physical review has occurred. The user now authorizes resuming
work. Admit this interrupted checkpoint only after verifying production/method/
qualification/source/data hashes, finite tensors, Adam counters and exact state
restoration. Test6 discarded updates at this actual mixed-stage counter (2+2
with a2-step replay), including optimizer/RNG equality. Do not repeat the48-update
original qualification. This does not qualify a failed or numerically invalid
actor; any nonfinite state, changed provenance, failure marker or incorrect
counter refuses recovery. Record any uncheckpointed work as unknown/lost, not
completed learning. No fabricated deadline result or runtime finish.

The scientific method and single16384 endpoint remain unchanged. New execution
adapters scripts.continue_intrinsic_fit and scripts.review_intrinsic_continuation
validate an explicit interruption receipt, while retaining the original learner,
data/sampler, optimizer, source qualification and physical review implementation.
First continuation restores only the admitted7168 checkpoint; subsequent segments
require a real normal-deadline result and saved optimizer/RNG. No failed actor
or engineering artifact can resume. Actual zero-update CLI resume and incomplete
review refusal must pass before positive-duration work. No replay selection.

Daytime CPU-only: one Torch/BLAS thread, AIRA2GiB, learner/runtime/outer/AIRA
1500/1560/1590/1620s, WITHOUT --overnight. No GPU allocation. Estimate20–30min
for the remaining9216 updates using earlier observed throughput; shared load
may require another bounded segment. Qualification2GiB,180/210/240s. CLI check
2GiB,240/270s, child runtime90s. Do not restart expired overnight compute.

At complete endpoint the new reviewer delegates the unchanged calm6s→mild6s→
calm30s gates, each>=6/8 and zero invalids, and records real continuation/runtime
provenance. Build the existing --intrinsic comparison and software-browser checks;
inspect successes and complete falls. Both retained pins/final tests unchanged.
Rearm one completion watcher against the actual new host runtime, with daytime
CPU wording; a later user pause still cancels it. Update progress and ownership.
