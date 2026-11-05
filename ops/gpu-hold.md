# GPU-only gaming hold

User instruction received 4 November 2026, approximately 22:21 Europe/Tallinn:
hold off any GPU-using work until 01:00 while the user games.

**No project GPU work before 2026-11-05T01:00:00+02:00 (Europe/Tallinn).**
This includes CUDA, hardware rendering and hardware video encoding, even light
work. The usual 00:30 nightly start does not override this hold. CPU-only work
and its bounded completion reviews remain authorized, with modest desktop load.

At 22:22, both AIRA running and queued sections were checked. The only owned
job is the CPU-only broad-mocap continuation; no queued owned jobs and no owned
compute or graphics GPU allocations were found. No process needed stopping.
Evidence: `artifacts/runtime/gpu-hold-20261104.json`.

After 01:00 the existing GPU authorization and aggregate budgets apply, subject
to any later user instruction. This hold does not extend the 08:15/08:25/08:30
overnight wind-down deadlines or change the fixed training endpoint.

The historical full-work pause marker `ops/work-paused.md` is unchanged so the
active CPU completion watcher remains valid. Read this hold and current user
messages before any GPU launch, including from a scheduled prompt.
