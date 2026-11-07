# Mobility endpoint interface, before native qualification

This separate adapter prepares the sealed600-case acquisition review without
editing any of the25 active training sources or the historical native recorder.
It accepts only a verified complete131072-transition/130560-update production
endpoint from the mobility root, with exact source/pin/artifact identities.
The unfinished100k task baseline and intermediate mobility actors are refused.

After the usual case reset, only the current command changes. Each successful
native interval records the command executed at its start and its post-step time.
The next command is available before the next actor call; no pose, activation,
contact, diagnostic or fall-monitor reset occurs at switches. Failed integration
does not fabricate a successful interval. Full-fall tails retain the existing
recorder semantics; commands after the30s requested horizon hold their endpoint.

Metrics exclude the initial t0 frame from interval alignment. Saved actual commands
must match the sealed schedule. The old recorder's fixed1m/s diagnostic remains
archived and is explicitly replaced in the adapter report. First-step faults stay
in denominators with zero survival and no invented velocity error. Full falls
cannot pass acquisition. Base traces and new command files are hash-checked on
continuation; changed or incomplete cases cannot be silently replayed.

This milestone runs SIX focused CPU tests with mocked integration/synthetic traces
and an actual admission refusal for the saved incomplete segment3. It performs
ZERO physics, learned inference or optimizer updates and loads no learner weights.
The passed case/metric plan is reused by hash, not rerun. CPU3GiB/one thread,
CUDAhidden,180worker/210AIRA/600absolute seconds including queue; scratch under
/home/mark/tmp/human-fly/mobility-20261107. Preserve failures and partial outputs.
Output artifacts/verification/mobility-evaluation-interface-20261107.

A pass qualifies the interface checks only. Actual dynamic-command native parity,
the complete resumable600-case runner, source-cluster summaries, heading/contact
diagnostics and viewer routing still need completion before endpoint physics.
Use new, explicitly bounded discarded fitting-only checks for changed native
routing; do not repeat passed recorder/actor/optimizer qualifications or evaluate
an intermediate actor. No acquired skill, recovery selector or promotion follows
from this interface milestone. Retained pins and unopened finals stay unchanged.
