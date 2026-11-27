# Do not delete: live inputs of the night jobs

On 20 Nov 2026 a disk cleanup removed `venv-cuda` and its uv cache; the 01:00 night run failed its smoke stage
(`FileNotFoundError: .../venv-cuda/bin/python`) and was relaunched at 01:30 after a rebuild. Delete from this
list only after checking that no night job and no scheduled check needs it.

| Path | Size | Used by | Rebuild if lost |
|---|---|---|---|
| `/home/mark/tmp/human-fly/venv-cuda` | 7.4 GB | every GPU stage (`CUDA_PY` in `scripts/night_orchestrator.py`, `human_fly.runtime`) | `.venv/bin/python -m scripts.install_cuda` under `aira confine --memory-reserve 3G` (about 8 min plus queue wait; needs network; rewrites `requirements-cuda.lock`) |
| `/home/mark/tmp/human-fly/cache/uv` | 7.3 GB | download cache for the rebuild above | safe to delete only if a rebuild can re-download (about 4 GB of wheels) |
| `/home/mark/tmp/human-fly/sources/{msgym,flywire-v783}` | 0.5 GB | the CUDA env installs `msgym` from here; the fly graph | no scripted rebuild |
| `/home/mark/tmp/human-fly/claude/clip-bank/{bank,dev-bank}.npz` | small | tracker training and evaluation | `scripts/build_clip_bank` |
| `/home/mark/tmp/human-fly/claude/night-20261116/B-sigma/main-t1/ppo-00193.pt` | 54 MB | seed of the 20 Nov arms | none (a night of training) |
| `artifacts/claude/bc/graph-bal2x/checkpoint.pt` | small | the teacher-walk student every tracker starts from | none |
| `artifacts/verification/free-root-20261104/model.mjb` | small | the world model | none |
| `/home/mark/tmp/human-fly/claude/dagger/bal-r{1..4}`, `claude/bc-cache` | 12 GB, 6.8 GB | T3 behaviour-cloning stage and `scripts/train_bc.py` | long DAgger and BC runs |

Removed on 20 Nov (owner's decision): `archive-20261110` (common-sequences and common-students data); the older
campaign scripts that read it will fail (see `ops/disk-cleanup-20261110.md`).

## Prune of 27 Nov 2026 (owner asked to free disk)

Deleted from `claude/` scratch: every intermediate `ppo-NNNNN.pt` and `tracker-NNNNN.pt` of the night folders (20261112–20261127) except
the saves kept below; the per-case `traces.npz` and `initial.npz` of the review-matrix runs (`night-20261127/review/full/*`; the
`metrics.json` and `report.json` stay); the review-adapter scratch runs; the smoke folders and the 10–16 Nov campaign folders
(`ppo-bal2x-head`, `ppo-bal2x-ctrl`, `ppo-adapt-6h`, `ppo-adapt-gate`, `teacher-sweep5`, `clamp-gate`, `refw-controls`). About 22 GB.
Kept: `ppo.pt` in every arm; K `ppo-01485/01581`, `tracker-01485/01581`; L `ppo-01774`, `tracker-01745/01774`; M `tracker-01635/01759`;
P `tracker-01986`; Q `tracker-02000`; G `ppo-01037`, `tracker-01037`; F `ppo-00527`; B-sigma `ppo-00193`; I `tracker-01233`; J `tracker-01232`.
Not touched (inputs listed above or referenced by docs): `dagger/` (12 GB), `bc-cache/` (6.8 GB), `balance/`, `offset/`, `rs/`,
`venv-cuda`, `cache/uv`, `sources`, `clip-bank`, the repo's `artifacts/` (18 GB).
