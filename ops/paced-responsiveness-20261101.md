# User-requested live GPU responsiveness test

Requested on 1 November evening: launch GPU training now so the user can assess
desktop responsiveness with synchronized pauses enabled.

- Resume the retained 300k graph imitation initializer after checking SHA256
  `2e3f9dc68d23872a007b1f1be45061e4e64423119ae47c887bbb4712e11b07d0`.
- Train a separate copy for up to 50,000 additional batch-32 updates, retaining
  the existing qualified training data and loss. This is a real training workload
  for a responsiveness test, not a proposed recovery improvement or promotion.
- Use `human_fly.runtime --gpu-daytime --seconds 600`: synchronize GPU work at
  block boundaries and sleep 1 ms after at least 5 ms of accumulated work.
  Individual blocks may exceed 5 ms; this is not a preemption guarantee.
- Bound AIRA to 660 seconds and 5 GiB host RAM. Framework allocator cap: 2 GB.
  Whole-device VRAM upper-bound watchdog: 9 GB, user project ceiling: below 10 GB.
- Save every 5,000 updates into
  `artifacts/imitation/paced-responsiveness-20261101`, preserving all previous
  checkpoints and the retained-controller manifest. No physical evaluation or
  final-test selection is part of this test.
- Observe pacing counters, resource telemetry and user feedback. If the desktop
  becomes sluggish, stop this owned job before changing pause/batch settings.
  Record completion/timeout, achieved updates and measured usage in progress.md.

## First attempt and retry

The first AIRA scope waited about 3.5 minutes for RAM admission, then ran from
21:28:22 to 21:29:19. The GPU monitor stopped it on an NVML CLI query timeout.
Whole-device VRAM peaked at 861,929,472 bytes; owned GPU allocations were released.
The 5 GiB host cap was reached. The trainer finished loading at 21:29:04 and
recorded initial validation with pacing enabled; it did not reach its first
5,000-update checkpoint. No steady-training responsiveness conclusion follows.

Retry in `artifacts/imitation/paced-responsiveness-20261101-r2`: retain the same
GPU pacing, batch size, workload and strict telemetry guard, but give the scope
6 GiB host RAM and report/checkpoint every 1,000 updates. This tests whether host
memory pressure contributed to the monitoring timeout without weakening the
VRAM watchdog. Host-memory pressure is a hypothesis, not an established cause.
The retry remains bounded to 600 seconds of supervised work / 660 seconds AIRA.

The second attempt also stopped on the full XML query timeout, after 3,000 saved
updates and 1,914 synchronized yields. Peak host RSS was 3,501,256 KiB, below the
6 GiB cap; increasing host memory did not resolve the monitoring failure.

Third attempt: same workload, 6 GiB host cap and pacing, output
`artifacts/imitation/paced-responsiveness-20261101-r3`. The GPU supervisor now uses
the selective UUID/total/free query rather than querying every GPU subsystem.
It requires exactly the authorized GPU in the inventory, counts the entire
device including graphics and reserved overhead, and retains the same 3-second
fail-closed timeout and 9 GB stop threshold. CPU-only owned-process checks retain
their previous XML path. Eighteen monitor tests pass; three idle preflight pairs
agree with the full XML total exactly. Sustained-load verification remains part
of this attempt, not established by the idle check.

Attempt r3 also timed out on telemetry after 4,000 saved updates. Selective
querying did not resolve the sustained-load failure. Its peak host RSS was
2,853,900 KiB, and VRAM remained below 0.87 GB.

One lower-duty attempt follows, `paced-responsiveness-20261101-r4-10ms`: resume
300k into a separate output and target 20,000 updates, using the new explicit
`--gpu-pause-ms 10` option. Work target remains 5 ms; sleep occurs after CUDA
synchronization. Batch 32, 6 GiB host RAM, 600/660-second limits and the same
fail-closed monitor remain in force. Nineteen runtime and four pacing tests pass,
including validation of the configurable pause and synchronization order. Stop
after this attempt if telemetry again fails; do not keep launching retries.

## Completed 5/10 ms test and explicit follow-up

Attempt r4 completed all 20,000 updates normally at 21:49:39. Training plus final
validation took 533.90 s, with 18,390 synchronized yields and 193.59 s measured
sleep; peak whole-device VRAM was 861,929,472 bytes. The user reported “all fine,
didn't even notice.” The retained 300k policy is unchanged; this workload does
not establish a locomotion improvement.

The user then explicitly requested **20 ms work + 5 ms pauses now**. Added the
bounded `--gpu-work-ms` option (positive through 20 ms) and updated worker checks;
20 runtime and six pacing tests pass. Attempt r5 uses
`--gpu-daytime --gpu-work-ms 20 --gpu-pause-ms 5 --seconds 600`, batch 32, 6 GiB
host RAM, 2 GB framework allocator and the same conservative 9 GB VRAM watchdog.
Resume the original retained 300k parent into
`artifacts/imitation/paced-responsiveness-20261101-r5-20ms-5ms`, targeting 20,000
additional updates with checkpoints every 1,000. AIRA timeout remains 660 s.
This is a new user-requested pacing test; physical evaluation and controller
promotion are not part of this workload.

Outcome: r5 ran 22:17:08–22:18:14 and stopped on a three-second selective memory
query timeout. It saved 2,000 updates, with 777 synchronized yields / 4.097 s sleep
by the last checkpoint, and peaked at 861,929,472 bytes VRAM. Post-stop verification
showed no owned scopes and 17 MiB / 0% device usage. No further retry was started.
The 20/5 ms profile's desktop comfort is not yet reported; keep the successful
5/10 ms profile as the current operating choice. Query stalls remain unisolated.
