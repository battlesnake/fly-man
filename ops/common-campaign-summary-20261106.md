# Saved final comparison table

After all 27 fixed endpoint reviews finish, run:

```text
.venv/bin/python -m scripts.summarize_common_students --output artifacts/repertoire/common-students-20261106/comparisons/all-27
```

This is descriptive report extraction, with no model loading, inference, optimizer
or physical simulation. It refuses incomplete or failed reviews before creating
output. It reuses campaign/endpoint validation and the explicit fresh-retry route;
the interrupted original graph actor cannot be substituted. Checkpoint identities,
the common 500-case matrix, review source, normalization and target exposure must
match. It does not reread raw traces or replace the completed per-run case audits.

The JSON includes all five conditions, all three seeds, survival, invalids, mean
failure-free time, progress and velocity error. The Markdown table keeps individual
seed values separate. There is no new pooled confidence interval, significance
test, model selection or promotion. The 13,500 cases share ten source families;
they are not 13,500 independent starts. Teacher-state coverage is not student-state
aggregation, and fixed target exposure does not establish optimizer convergence.

Use bounded CPU AIRA (512 MiB, 90 s worker / 120 s AIRA) with CUDA hidden. Preserve
existing output rather than overwriting it. Inspect the actual table against the
underlying reports and record measured cost. This new reporting script is prepared;
no completed full comparison is claimed until the remaining physical reports exist
and the actual command succeeds. Active learner, recorder and analysis sources
remain unchanged. Existing overnight deadlines and later pauses apply.

For the remaining third-seed 16k gallery and 16k→160k contrast, after the last
GRU review completes, the reusable saved-data wrapper is:

```text
.venv/bin/python -m scripts.postprocess_common_group --campaign artifacts/repertoire/common-students-20261106/campaign.json --dose 160000 --gallery-dose 16000 --seed 61106113 --low-campaign artifacts/repertoire/common-students-20261106/campaign.json --low-dose 16000 --output artifacts/repertoire/common-students-20261106/comparisons/16000-61106113 --contrast-output artifacts/repertoire/common-students-20261106/comparisons/data-dose-61106113
```

Use 3 GiB CPU AIRA, 420 s outer / 450 s AIRA and a bounded absolute queue+job
deadline before 08:25. Attach the existing generic completion watcher. The wrapper
invokes the unchanged contrast, viewer and software-browser checks. A completed
browser check still needs screenshot inspection. Preserve partial outputs and
repair only unfinished postprocessing. The larger third-seed wrapper is already
queued under its own watcher; do not launch a duplicate.
