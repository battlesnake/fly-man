# GPU desktop lockup — 9 November 2026, ~17:30 Europe/Tallinn

The user reported the Windows desktop locking up (cursor frozen; had to message
over SSH) while Claude ran paced daytime GPU behaviour cloning
(`human_fly.runtime --gpu-daytime --gpu-telemetry inproc`, the existing 5 ms
work / 10 ms synchronised pause duty cycle, batch 4096, peak device memory
1.8–2.7 GB). The same runs also showed a multi-second stall of the CUDA process
inside the WSL driver (heartbeat stale 5.2 s; process unkillable for >5 s).

Decision: **no daytime GPU work** until the user explicitly re-authorises it,
despite the AGENTS.md paced-daytime permission. The 5/10 ms cooperative duty
cycle does not protect the WSL/WDDM desktop with these kernels. Night-window GPU
work also needs the user's go-ahead before it is resumed by Claude. All jobs
were killed at the report; GPU confirmed idle (17 MiB, 0%).

Possible gentler settings for any future trial (untested): batch ≤1024,
`--gpu-work-ms 2 --gpu-pause-ms 30`, short jobs, user present to judge.
