# Status: CUDA execution unqualified; superseded by the CPU experiment

The CUDA qualification failed exact continuation after 24 engineering updates,
and strict telemetry also interrupted execution. No CUDA production was started.
Preserve its artifacts; do not relaunch from a delayed qualification notification.
The separately qualified CPU fit is now active. Read
[the CPU declaration](noise-coverage-cpu-fit-20261105.md),
[next review request](next-review-request.md) and current progress first.
The original declaration below remains as historical evidence.

# Broader physical-error coverage and fitting dose — 5 November, 02:34

The noisy-teacher control passed8/8 four-second trials and64/64 pure1.5-second
continuations, with6400 finite native decisions. It supplies4800 qualified pure
teacher rows, in addition to the original4800-row bank. Nominal intentions during
noisy execution remain excluded. Both previous4096-update graph fits are rejected
and cannot initialize this method.

## Fixed learning declaration

Fresh initializer7d09e39d4ccd568f295bfa7b6fd28e4f25722e16cba5df48882fc1b82250365d.
Exactly16384 supervised updates: first2048 use128 original rows; the rest use
64 original plus64 randomly sampled qualified noisy-state continuation rows.
No special first-row weighting and no old student-takeover archive. This changes
data coverage AND optimization dose; it is not a one-factor causal comparison.
Same Adam3e-5, gradient clipping1, equal leg/upper action+excitation losses, fixed
fly graph, learned encoder/decoder and2304 physical/skill/velocity/rate inputs.
No clock, phase or reference enters the actor. Later task-only learning must
remove teacher/reference losses. No intermediate selection or failed actor reuse.

Production root `artifacts/repertoire/noise-coverage-fit-20261105`.
Algorithm `free-body-noise-coverage-v1`. A normal deadline can continue only this
same16384 endpoint with exact optimizer/RNG/counters. Any failed actor is excluded.
Training failure must save a failure receipt; never interpret an ordinary segment
result as the complete endpoint.

## GPU qualification and bounds

Reuse existing native/reset/graph and resource-guard evidence. Before CUDA, run
the existing runtime/allocator/pacing unit checks in a bounded CPU scope, verify
current Tallinn time and both owned AIRA sections, and inspect actual GPU memory.
Use the existing overnight supervisor with whole-device total-minus-free VRAM
monitoring as an upper bound on aggregate project usage, a7GB stop threshold,
8GB absolute authorization, compute lock and project-only cleanup. Configure
the Torch allocator at2,000,000,000 bytes before moving the graph to CUDA.

New engineering qualification must check CPU/CUDA action agreement on fixed
training inputs (max absolute error<=1e-4), actual8→16 optimizer/RNG restoration
at both original-only and mixed sampler phases, unchanged frozen graph and
CPU-native inference compatibility after learning. Synthetic counter placement
at2048 is engineering only. Use deterministic CUDA algorithms and preserve any
failure; no silent tolerance relaxation or engineering-weight reuse. All random
sampling stays in the saved CPU generator; also checkpoint CPU/CUDA RNG states.
No native physics in this engineering check. This is night-only CUDA; no new
daytime entrypoint is admitted without a separate actual pacing qualification.

GPU qualification: AIRA host3GiB, VRAM reservation3GiB, runtime/outer/AIRA
300/330/360s. Fresh training: host3GiB, VRAM reservation3GiB, learner/runtime/
outer/AIRA1200/1260/1290/1320s per segment. GPU memory includes context/driver
overhead, not just tensors. Measure actual throughput/VRAM before prediction.
CPU estimate is roughly40 minutes from the prior fit; GPU cost is unmeasured.
Use `--gpu` unpaced overnight, no concurrent project rendering or CUDA. GPU
hold expired01:00 unless superseded. Stop new experiments08:15, jobs08:25 and
report08:30. No other GPU or paid compute.

## Native fixed-endpoint review

Atcomplete16384, evaluate on CPU with the actual quaternion body and saved
original development starts40–47/index100. Same six-second calm criterion,
>=6/8 and no invalid trials; preserve every fall. Only if that passes, run eight
mild-pulse six-second trials. If both calm and mild-pulse sets reach6/8 with zero
invalids, run eight30-second calm trials and require>=6/8 (same physical progress
and lateral criteria). Report all gates separately. A short pass cannot qualify
sustained walking; even the30-second gate is not robust large-impulse recovery
or a learned multi-motion repertoire. Both retained pins stay unchanged.

Native reviews need3GiB host reserve because the prior teacher-loaded evaluator
reached its2GiB cap. Full fall tails and software viewers must be inspected. Do
not open final-test starts, change gates after results or promote from label loss.
If this fails, inspect the representation/privileged-target mismatch or move to
a separately qualified task-only method; do not keep repeating short weight/noise
variations without a new measured hypothesis.

## Correct interpreter (02:49 launch correction)

CUDA learner/qualifier children must use
`/home/mark/tmp/human-fly/venv-cuda/bin/python`; repository `.venv/bin/python`
is CPU-only and remains the native review interpreter. All55 CUDA lock versions
are verified. The first qualifier refused before updates and is preserved under
`artifacts/verification/noise-coverage-fit-20261105-cpu-environment-failure`.
The retry cold-loads fresh/trained engineering checkpoints in actual CPU `.venv`
for the same1e-4 action parity bound. No algorithm,gradient,gate or data change.

Qualification retry2 uses4GiB host reserve/cap after the measured2.74GiB peak;
VRAM reservation/allocator/watchdog and300/330/360s bounds are unchanged. It
preserves interrupted evidence and records actual update progress. Production
remains3GiB (one actor,no simultaneous CPU parity helper). Telemetry refusal
remains strict at three seconds; another interruption should favor a separately
qualified CPU execution path,not a weakened watchdog.
