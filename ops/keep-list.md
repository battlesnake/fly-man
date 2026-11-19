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
