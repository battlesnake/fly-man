# Resident Warp reset qualification — 9 November


The cache diagnostic completed normally:32 cycles/1024 worlds, zero integration,
87 NVML memory calls (maximum31.65ms), maximum sample gap0.304s and observed device
peak2.270GB. It does not clear the old integration-workload monitoring failure.
Actual exit/costs/cleanup are in the new `review.json`; no rerun is needed.

The new `warp_resident_reset.ResidentResetBank` adapter has three passing CPU
mock tests for cross-library synchronization, schema refusal and latched partial
failure. Existing tensor-reset checks are reused unchanged.

Next, `scripts.qualify_warp_resident_reset` uses four actual Warp worlds and at
most EIGHT GPU physical substeps (two one-step batches). There is no native
integration, teacher, learned inference or optimizer. Start from the same saved
fitting engineering state with distinct world x translations. Save two resident
templates, step once, then restore worlds0/2 while preserving worlds1/3 and every
unaffected occupied contact payload. Exact template/world-field equality is
required, followed by one contact-rebuild step with valid clock/finite state and
no overflow. All partial physical costs are saved before and after each step.

Use the same night-only fail-closed runtime with a NEW call trace, CPU3GiB /
VRAM2GiB AIRA, Warp1GB/Torch0.5GB allocators and unchanged7GB/8GB watchdog/cap.
Runtime180s/AIRA210s/600s absolute including queue. Output
artifacts/verification/warp-resident-reset-20261109/gpu; runtime prefix
artifacts/runtime/warp-resident-reset-20261109. Any failure remains preserved and
forbids a blind repeat. Passing is a bounded reset-isolation result, not sustained
rollout, large-world telemetry or production learning admission.
