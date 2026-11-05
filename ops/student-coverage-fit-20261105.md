# Fresh fit with longer corrections from student-visited states

The intrinsic fit completed 16,384 updates but is rejected at 5/8 six-second
calm trials. Its excluded correction-state errors remain much larger than its
original/noisy training errors. The next data collection completed 8,000 finite
native decisions: all eight four-second training sources and all 32 four-second
pure teacher continuations passed. Exactly 6,400 teacher rows are available.
No missing snapshots or invalids occurred. This does not show a new graph skill.
Finish the saved-data audit and software gallery/visual inspection before fitting.

Test one change to the completed intrinsic method: add the new teacher labels
and change the mixed-stage sampler. Fresh 7d09 initializer ONLY; never use the
rejected d21f state-provider weights, earlier failed actors or engineering weights.
Exactly 16,384 supervised updates. First 2,048 use 128 original teacher rows;
then each batch uses 64 original, 32 noisy-teacher and 32 current-student
continuation rows. Sampling is uniform within each dataset. The existing 4,800
original and 4,800 noisy rows are retained. No additional data collection or
DAgger rounds are part of this fixed endpoint. Compared with d21f this changes
the distribution of the latter half of each mixed batch, not the fitting dose.

Encoder/decoder plus neuron gains/biases learn, fixed signed graph wiring and
all motor commands through the graph. Physical-state/command actor has no
teacher clock, phase or reference. Adam 3e-5, clipping 1, existing action plus
excitation losses and equal leg/upper weighting remain unchanged. Teacher labels
use privileged reference information during pretraining. Later task-only
learning must end teacher/reference losses. No learned repertoire claim.

Version free-body-student-coverage-cpu-v1. Root
artifacts/repertoire/student-coverage-fit-20261105; qualification at
artifacts/verification/student-coverage-fit-20261105. CPU .venv, one Torch/BLAS
thread, no CUDA. Reuse sealed body/graph/native/intrinsic qualification. Qualify
only the changed data/sampler: 26 actual discarded updates (one original update
for each old/new method, then mixed 8+8 with an exact eight-update optimizer/RNG
replay). Check first-phase identity, sampled rows/counts, exact restore, unchanged
buffers and refusal of changed dataset/sampler/device. Synthetic counter placement
at 2,048 is engineering only, not production experience. Then actual zero-update
CLI launch/resume/incomplete-review refusal, with daytime runtime routing.

Qualification CPU3GiB,180/210/240s runtime/outer/AIRA; launcher CPU2GiB,
240/270s outer/AIRA, child runtime90s. Only after both reports and input/source
hashes pass may scripts.train_student_coverage start the fresh endpoint.
Production CPU2GiB, learner/runtime/outer/AIRA1500/1560/1590/1620s; omit
--overnight during the current daytime authorization. Estimated 35–50 learner
minutes from the completed intrinsic fit, measured rather than promised.
Periodic atomic checkpoints; normal-deadline continuations only to this SAME
endpoint with exact optimizer/RNG restoration and source hashes. Failed or
signalled actors cannot resume through the normal deadline path; no intermediate
selection. Bind each completion watcher to the actual owned runtime PID/start.

At complete 16,384 use scripts.review_student_coverage with the actual completed
segment under bounded3GiB CPU supervision. Unchanged admission: eight calm6s
starts40–47, >=6/8 and zero invalids; only then eight mild6s, >=6/8 and zero
invalids; only then eight calm30s, >=6/8 and zero invalids. All required. Native
review reuses the sealed implementation with this method's version/root/runtime
validator. Save full falls, compare per-case gains/regressions with the previous
intrinsic review without rerunning baseline physics. Build/check a physical
viewer and inspect actual successful walks/falls. Retained pins unchanged and
unopened final tests closed. If rejected, preserve it and diagnose the measured
gap rather than adjusting this endpoint or training from its intermediate.
