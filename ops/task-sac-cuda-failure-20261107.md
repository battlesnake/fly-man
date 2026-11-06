# Preserve and diagnose the first SAC CUDA check

The first check ended with worker exit1, not an ordinary deadline. All12 GPU
engineering updates and exact state comparison finished; the later CPU-action
result loader rejected a `torch.torch_version.TorchVersion` metadata object.
Original report remains passed=false. All tensors remain excluded from production
and no failed learner is resumed. Do not repeat completed updates or physics.

Independent pacing evidence also fails the declared bound: the first update's
five phase durations were64.393/126.017/3.403/35.314/12.196ms. Remaining55 update
phases were below20ms. All53 pauses were synchronized and at least10.064ms;
whole-device peak1,224,736,768bytes. These wall times include host work and CUDA
synchronization; the cause of the cold delays is not established. Initialization
also reached1.511s. Neither low VRAM nor later faster phases erases this failure.

`scripts.audit_task_sac_cuda_failure` is artifact-only: preserve hashes of original
reports, console, runtime, source files and tensor files; narrowly allow the
known TorchVersion class from this locally generated, hash-checked CPU result;
save a separate tensor-only result with plain-string version metadata. Never
use weights_only=False or overwrite originals. It does not rerun CPU inference,
GPU operations, physics or optimizer. Trained CPU/CUDA action comparison remains
unfinished because the transient CUDA output was not saved before the load error.

Save failure-audit/report.json and phase-wall-times.png, inspect the plot, and
record ordinary audit exit separately from the failed original check. CPU2GiB,
90worker/120AIRA/600queue-plus-execution, CUDA hidden, one thread. Scratch
/home/mark/tmp/human-fly/task-sac-failure-audit-20261107. No qualification/admission
or tolerance relaxation follows. Next evidence needed is bounded kernel/host
timing attribution on fresh discarded engineering state, plus only the unfinished
four-frame inference comparison from the existing frozen engineering package.
