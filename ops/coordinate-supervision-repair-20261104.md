# Coordinate experiment supervision interruption

Declared at 04:16 on 4 November, before a fresh restart. The original production
job stopped at 02:37:35 on a three-second full-XML nvidia-smi timeout. Runtime
`20261104T022920-3515825.jsonl` records supervision_error, returncode -15 and zero
last/peak observed project VRAM. Last completed update: 40,960 decisions, ten
updates, zero numerical terminals, 6,170 initialization decisions. The number of
additional unoptimized physical decisions at interruption is unknown. No final
result/failure report was written; this is not a normal deadline or an endpoint.
Do not resume or physically evaluate any partial actor. Preserve all bytes.

## Infrastructure repair, no learning change

Add an opt-in selective CPU monitor: verify exactly the authorized GPU and its
PCI identity, then request only its process list (including graphics, compute,
and other resource users). Reject missing/extra devices, unavailable/malformed
accounting and unknown owned memory. Keep each query bounded to three seconds,
no blind retry, and stop on any owned allocation. The existing whole-device GPU
watchdog and its thresholds remain unchanged. The broad XML path stays available
for legacy evidence. This is reduced query scope, not disabled monitoring.

NVIDIA documents that --display=PIDS selects process information, that --display
cannot combine with XML, and that --query-compute-apps alone omits graphics:
https://docs.nvidia.com/deploy/nvidia-smi/index.html . Plain text output is not a
stable API; parse the supported schema strictly and refuse unfamiliar output.
Record actual live output shape, query timing and failures. No reliability claim
beyond the measured probe.

The completion watcher must also inspect its explicitly bound runtime record.
A finish/error or vanished/reused supervisor identity without a training result
must wake review promptly, not wait for the two-hour deadline. Never interpret
that event as a completed training endpoint. Preserve later-pause cancellation,
idempotent delivery and the same conversation. Validate against the real saved
interrupted log, synthetic partial log writes and an actual short supervised job.

Qualification: parser/accounting/timeout tests, real repeated selective versus
XML owned accounting, actual small CUDA allocation detection and release under
the existing GPU watchdog, owned process-group timeout cleanup, and watcher
exit detection. The CUDA probe is telemetry engineering only, not new model
training; cap its allocation and preserve the overnight aggregate limit. No
repeat of the completed native parity or optimizer qualification is needed if
all learning/physics source bytes remain identical. Archive the changed runtime
source separately and verify that source difference explicitly.

## Fresh restart only

After infrastructure qualification passes, archive the interrupted directory as
`artifacts/recovery/prefix-coordinate-20261104/supervision-interrupted-0`, with a
hash-preserving relocation receipt. Its checkpoints remain unselectable. Start
`training-restart-1` fresh from c8c81fc2… and empty optimizer state, same declared
seed, model, basis, reward, curriculum, 262,144-decision endpoint and physical
gates. This is an infrastructure restart, not an added search over endpoints.
No partial actor is loaded. Both retained pins/final tests remain unchanged.
Use bounded 4 GiB AIRA CPU supervision with the qualified selective check and
overnight cutoff. Arm and verify the watcher against the actual new runtime log.

### Actual format and WDDM qualification detail

The first CUDA probe exposed a colonless `Processes` header and lowercase
`instance` fields. The strict parser refused these rather than assuming zero.
Both failed probe bytes are preserved. The observed process row also reports
`Not available in WDDM driver model` for memory. NVIDIA documents this platform
limitation. Qualification therefore requires detecting and **refusing unknown
owned memory**, agreeing with the legacy XML check, rather than inventing bytes.
The whole-device watchdog remains responsible for the probe's actual VRAM bound.
An empty owned process list must still yield zero; graphics/compute/other types
and malformed fields remain covered by explicit refusal tests. This changes no
learning setting, threshold or authorization.
