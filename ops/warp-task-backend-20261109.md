# Resident task collector integration — 9 November

Implement calm, fixed-command GPU backend for the existing bounded collector:
700 actual excitations in[0,1],10x2ms steps per decision, refreshed observations/
mechanics, existing task reward, fall detection and explicit per-world resets.
No new reward claim, teacher or policy. Native fall semantics sampled every20ms:
pelvis/sacrum/skull floor contact; low/tilted for0.24s; task pelvis below0.4m.
Use integer episode ticks for the dwell clock; preserve initialization sampling.
Refuse invalid state/capacity/clock and latch any partial failure. Record attempted
and completed world-substeps; no retry. All streams explicitly synchronized.

Six NEW CPU-only tests check native monitor duration/interruption, contact holes,
selective monitor reset, invalid heights, actual-next-value before resets through
the collector, partial integration refusal/counters, and action/boundary refusal.
768MiB/90AIRA/600absolute seconds; zero physical work/inference/optimizer/GPU.
After these six passed, static review added occupied-contact owner-range refusal:
one new test and the three affected fall regressions passed separately. Initial
passes and their source identities are preserved; no old simulation was repeated.

Only after those tests and the separate28-state feature precision check have
normal verified exits may scripts.qualify_warp_task_backend run. Its receipts
must bind exact source hashes. Existing original strict feature failure is not
converted to a pass. Existing resident-reset qualification is reused.

Prospective actual integration: four worlds from one archived fitting-engineering
initial state, resident one-template bank, constant0.1 muscle excitation, fixed
forward0.5m/s intent. Three decisions/world, exactly120GPU substeps; no native
steps, learned inference, teacher or optimizer. Per-world horizons1/2/3/4 produce
resets[0],[0,1],[0,2]. Check actual-next bootstrap values, physical fields of
untouched worlds, exact restored integration fields, final ticks/IDs, finite GAE,
capacity/clock and no unexpected fall. Save rollout and partial-work counters.

GPU night-only --gpu/NVML, CPU3GiB/VRAM2GiB,180worker/210AIRA/600absolute including
queue; Torch0.5GB/Warp1GB allocators and unchanged7GBdevicewatchdog/8GBcap. New
exclusive trace/artifacts, no automatic retry. Current backend is intentionally
calm engineering: perturbations, reference/imitation reward, learner, full disk
resume and sustained/large-world telemetry remain PENDING after any pass.
