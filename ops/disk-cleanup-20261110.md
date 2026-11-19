# Disk cleanup, 10 November 2026

The user reported low disk space and asked to remove older results that are no
longer needed. Root filesystem: 906 GB used / 51 GB free (95%) before,
695 GB used / 262 GB free (73%) after. `artifacts/` (untracked by git) went
from 175 GB to 18 GB.

**Deleted (permanent): 48,445 binary files, 133.9 GB**: `.npz` rollout traces,
replay buffers and datasets, and `.pt` checkpoints of closed or rejected
experiments. Full list with sizes: `ops/disk-cleanup-20261110-deleted.tsv.gz`.
Every `.json`, `.jsonl`, `.html`, `.png`, `.txt` and `.log` file was kept, so
reports, metrics, review viewers (self-contained) and the provenance referenced
by the docs remain readable.

**Never touched:**
- live inputs, found by tracing every file the current pipelines open (balance
  teacher, review world, student loading, resets, PPO episode setup):
  `artifacts/imitation/fullbody-teacher-train/seed-10..49` (training and
  development walking sources), `artifacts/verification/common-native-review-20261106/cases.json`,
  `free-mocap-data-20261104`, `free-root-20261104/model.mjb`,
  `free-teacher-closed-loop-20261105`, `free-teacher-feedback-v2-20261105`,
  `repertoire-walk-v2-20261104` reports;
- retained pins from `configs/retained-controller.json`: the 300k and 250k
  checkpoints, the behaviour anchor and its decision evidence;
- `artifacts/claude`, `artifacts/mocap`, `artifacts/stage0`, `artifacts/analysis`.
No final-test starts exist on disk (none opened; legacy 1000-1019 excluded).

**Moved to the scratch disk, symlinked back (34 GB):**
`artifacts/teaching/common-sequences-20261106` and
`artifacts/repertoire/common-students-20261106/data` now live under
`/home/mark/tmp/human-fly/archive-20261110/` (copies verified with `diff -rq`
before the originals were replaced by symlinks).

After the cleanup the dependency trace was re-run: all worlds, resets and the
student load cleanly, and the running PPO job was unaffected.

**Follow-up, 11 November.** The dependency trace covered the pipelines but not
the tests: three parity tests read native states from
`artifacts/verification/full-recurrent-mobility-20261107/native` and
`native-task-recorder-20261107`, both deleted. They now read regenerated, git-tracked
fixtures in `tests/fixtures/` (`scripts/make_native_state_fixture.py`: three
native states and 60 recorded native task rewards from training source 10).
The legacy `mjwarp-native-fixture-20261102/fixture.npz` was also deleted; it is
only used by `scripts.mjwarp_tools.fixture()`, which the handoff says not to use
for new diagnostics, and can be regenerated with the script beside it. The full
suite (399 tests, TMPDIR set) passes.

**Archive deleted, 20 November 2026.** The owner deleted
`/home/mark/tmp/human-fly/archive-20261110/` (33 GB: the common-sequences teaching data and the
common-students data) on low disk space. The two symlinks into it were removed:
`artifacts/teaching/common-sequences-20261106` and `artifacts/repertoire/common-students-20261106/data`.
The older campaign scripts that name those paths (`run_common_student_batch.py`, `qualify_common_students.py`,
`prepare_imitation_split.py`, `start_common_gpu_batch.py` and others) will fail until the data is regenerated.
The tracker trainer, night orchestrator and tracker evaluator do not use it.
