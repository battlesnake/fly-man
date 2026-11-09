# Tendon precision attribution — 9 November

Separate diagnostic after the preserved observation parity failure. Reuse its
three saved fitting engineering states to collect previously unsaved GPU site,
geometry and raw tendon/actuator caches. Zero integration, inference or learning.
Compare native tendon evaluation with GPU-derived geometry, then with float32
radius/wrap/gear parameters too. These hybrid caches are diagnostic only.
Record raw errors, worst actuator identities and exact integration-state
nonmutation. No tolerance change, qualification pass or actor admission follows.

Run scripts.analyze_warp_tendons once under night runtime --gpu/NVML, 2GiB host
and VRAM reservation, 180s worker/210s AIRA/600s absolute including queue.
Torch allocator0.5GB, Warp1GB, unchanged whole-device7GBwatchdog/8GBcap and owned
cleanup. New exclusive trace/output, preserve any failure without automatic retry.
Sources are hashed in the runtime declaration before launch. No changes to the
pinned Warp implementation or native body. Stop launches08:15/jobs08:25.
