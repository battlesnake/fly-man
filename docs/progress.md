# Recent progress

Earlier entries are preserved unchanged in [the archive through 8 November 01:22](archive/progress-through-20261108-0122.md).
Use [status.md](status.md) for the single current view. Append new measured entries
here; do not prepend another full campaign history to every job review.

## 8 November 01:51 — strategy reset and bounded scaling benchmark

Acted on the user's supplied Claude review. At 01:41:51, cancelled exact queued
recurrent segment 11 supervisor 3533604/start22466816 and its watcher. Both owned
host AIRA sections then empty; no worker result or production segment 11 existed.
The last verified segment 10 checkpoint 5c390f60… remains intact. Marked campaign
`truncated-by-decision`, no automatic continuation and no 600-case evaluation.
[Decision receipt](../artifacts/repertoire/full-recurrent-mobility-20261107/decision-stop-20261108.json).
Observed 261 training falls, mean 1.115709 s, without survival improvement; no claim
that there were no gradients or that graph recurrence itself is disproven.

Extended the existing benchmark, preserving its legacy entry point and outputs.
New current-body scaling uses the saved fitting-only engineering initial state
(seed 27/index 253); no native integration, actor reuse, teacher query or optimizer.
World counts 16/64/256/1024/4096 are attempted only while allocation estimates and
caps allow. Real CPU physical observations and resident dummy inputs distinguish
host costs from an optimistic GPU compute ceiling. Fixed physical controls prevent
the random timing network from changing the workload between modes.

Three new allocation-refusal/accounting/timing tests passed, 0.197 s admitted wall,
35,332 KiB peak. The bounded GPU job is queued as supervisor 4033077; no result is
claimed from submission. Existing runtime owns whole-device monitoring and cleanup.
All prior failures, pins, finals and closed campaigns remain unchanged. No priority
change or unrelated-job action. Original progress/status archived byte-for-byte
with hash receipts; historical ops paths preserved rather than breaking provenance.

## 8 November 02:07 — partial GPU measurements and initial interactive slice

First benchmark admitted after about8 minutes in the memory queue. Completed16/64
worlds measured458/1132 decisions/s with current CPU observations,684/2054 with
resident dummy inputs. Runtime stopped at256 worlds after a3-second nvidia-smi
query timeout. It records supervision_error, childSIGTERM, wrapper124; no optimizer
or actor failure. Peak device1,189,085,184bytes; scope23.846s, hostpeak3,272,196,096bytes.
Original artifacts preserved. Completed physical substeps51,536; interrupted point
could add up to163,840 unflushed substeps, explicitly unknown rather than fabricated.
Three cleanup telemetry probes passed42–55ms; no owned GPU process remained. One
explicitly audited completion of unfinished256/new1024/4096 is queued;16/64 skipped,
same watchdog, new per-interval counts/signal preservation. No automatic furtherretry.

Built web/game manual kinematic room with solid glass, open door, RGB64 sensor,
keyboard control, mouse swatter, full placeholder fall, replay/scrub/export. Four
CPU tests passed including20 seeded fixture exits and exact replay. Six real
softwareSwiftShader browser checks passed; first screenshots were rejected because
audience walls obscured the actor/fall. Cutaway audience view now preserves solid
sensor walls; fall display corrected. Browser first run wall20.55s, recordedpeak764MB,
exit0, but AIRA reported a descendant moving to Chrome's app scope. Exact escaped
PID and all owned browser processes are gone. New launch isolates DBus and waits
for exit; corrected visual check queued, original images untouched.

Saved-log audit of all27 complete fits confirms no held-out imitation loss was
logged. First-seed MLP final16 logged minibatch mean action MSE .00535/.00713/.00782
at16k/160k/1.6M; not common held-out scores or convergence evidence. All four final
segment10 checkpoint/native/RNG artifacts rehashed unchanged. No old physics,
qualification, fitting, closed collection or predictor rerun.

## 8 November 02:33 — bottleneck measured; monitoring failure isolated further

Third GPU attempt removed duplicate telemetry polling but still stopped on the
parent CLI's3 s timeout. It completed256 resident-input timing at3801 aggregate
control decisions/s. The saved256 host path measured1452/s (3.51of5.64 s in CPU
observations). At1024,12 host intervals measured1809/s with5.47of6.79 s in CPU
observations, then supervision failed.4096 was not attempted. No fourth unchanged
retry. Peak observed device2.53 GB, host2.94 GB;29.554 s admitted wall. GPU/scope
cleanup confirmed. Combined saved costs:339792 completed GPU physical substeps,
up to174080 additional unflushed/unfinished substeps; zero optimizer/teacher/native
integration. [Consolidated evidence](../artifacts/verification/mjwarp-scaling-summary-20261108.json).

Batched physical tensor features passed3 CPU saved-state tests in5.404 s admitted
wall,778 MB peak. No physics/inference/GPU. GPU cache refresh/collector still needs
validation. Corrected game v3 failed startup Runtime.evaluate timeout before scene
checks;62.598 s wall,484 MB peak, exit1, residual descendant killed inside AIRA.
No owned browser remains, and corrected visuals are not accepted. Original v1
checks/images and v2 queue interruption remain preserved.

Idle-device diagnosis found20 direct NVML reads matched CLI memory counters;
median .128 ms/max3.75 ms versus46–61 ms CLI. No CUDA computation. Initial typo
--receipt was refused before work and preserved; corrected --summary-file run
exited0,2.386 s wall,51 MB peak. Added an opt-in persistent telemetry helper with
same3 s deadline, UUID/inventory/counter refusal and bounded cleanup; default
runtime CLI path unchanged.4new plus20runtime regression tests passed in1.449 s,
21 MB peak. A bounded45 s discarded MLP/256MB allocation check now tests the new
reader under GPU load; no production learning is admitted from idle results.

Teacher checkpoint JSON confirms45M timesteps,50M planned; no callable or tensors
loaded. All historical checkpoints/pins/finals preserved. This turn's CPU/GPU jobs
use measured reservations; no priority change, paid compute, or unrelated actions.

## 8 November 02:45 — dense-load monitoring passed, Warp still fails safely

Opt-inNVML monitor passed45 s denseMLP load plus256 MB allocation,83500 discarded
inference batches, zerophysics/optimizer/teacher.169samples,maxgap2.307 s, observed
0.997 GB devicepeak,1.305 GB hostpeak,51.860 s admitted wall; normalexit0 andcleanup.
Its source, memory accounting and exit are in nvml-load-probe-20261108/verified.json.

Remaining1024resident/4096-if-fit benchmark then used this backend. At1024,30of32
intervals saved9092decisions/s before the same3 s response deadline failed under
Warp. No4096allocation attempted. Scopeexit124, runtime supervision_error/childSIGKILL;
308224recordedphysicalsubsteps,318464attempted, last10240 completionunknown.
Observed2.33 GBdevice/1.73 GBhostpeak,22.083 s admitted wall. No learning. This rules
out claiming the dense-loadcheck as reliableWarpmonitoradmission; causal driver/
schedulingdiagnosis remainspending. No furtherunchangedretry or limitrelaxation.

At02:44:56 BOTHownedAIRAsections empty; memorycounter returned to358805504bytes,
same idle baseline. Watchers were not installed because their jobs had already
exited; the unused load-checkmanifest is explicitly marked notarmed. A read-only
watcher dry-run approvalreview timedout once, then retry succeeded; no action was
left blocked by approval. Allfailedwork,partialcosts and sourcehashes preserved.
[Finalpartialsummary](../artifacts/verification/mjwarp-scaling-summary-20261108.json).

Current next work is actualWarpmonitor diagnosis and GPUcollector parity, followed
by a measuredlearnablePPO baseline. Correctedgamevisualacceptance also remainspending.
No controller improvement claimed, nooldactorcontinuation, no pins/final changes.

## 8 November 08:15 — overnight batch closed

Checked actual Europe/Tallinn time at 08:15:44 and reread current instructions,
pause/hold markers, status and handoff. BOTH owned AIRA sections are empty; the
host queue count is zero. No Human Fly worker service is running. The two failed
6 November services remain preserved as historical evidence; daily alarm timers
are waiting and were not changed. No job needed checkpointing or stopping.

The authorized RTX 5080 reports no compute/graphics processes. Total minus free
memory is 342 MiB, matching the earlier idle baseline; this includes driver memory
and is not a project allocation. No unrelated job was touched and no experiment
was launched during closeout. [Shutdown receipt](../artifacts/runtime/overnight-closeout-20261108.json).

Measured results remain those recorded above: partial GPU scaling evidence,
passed CPU observation checks, and a manual room prototype with visual acceptance
still pending. CLI and NVML monitoring both failed under Warp despite the separate
dense-load pass; long Warp training remains unqualified. The recurrent endpoint
stays truncated by decision, with its checkpoint preserved and evaluation cancelled.
No controller improvement or completed large PPO baseline is claimed.

Next work: diagnose actual-workload telemetry, validate the GPU collector, then
measure and train matched learning baselines. CPU prototype work can continue
under the existing daytime authorization. This overnight batch is closed; it does
not transfer unpaced GPU permission into daytime. Pins and final tests unchanged.

## 8 November 10:46 — WSL guidance and daytime CPU components

User flagged poor behavior from WSL host process calls and requested continuation.
Verified that /usr/bin/nvidia-smi and the WSL NVML library are Linux ELF files;
previous telemetry did not launch a Windows executable or PowerShell. This does
not exclude WSL driver/interface behavior as the cause. No new GPU diagnostic or
training was launched during this daytime continuation, and no cap was relaxed.
Both owned AIRA sections were empty before work.

Added batched native-v1 task reward terms, per-world termination/truncation masks,
and time-by-world PPO GAE. Four CPU tests passed against checksummed saved recorder
rows and synthetic edge cases, including fall-at-horizon precedence, timeout
bootstrapping and no advantage leakage across resets/worlds. The 12 saved rows
include four restored duplicates; these are equivalence checks, not new trials.
Cost2.157 s admitted wall/461 MB peak. This is a reusable task component, not a
newly selected imitation objective, GPU mechanics measurement, collector or learner.

Telemetry timeouts now collect Linux proc/cgroup scheduling evidence without
launching another command. Readers latch failures and refuse delayed replies on
reuse. Four CPU fault/counter/cleanup tests passed,1.364 s/17 MB peak. GPU timeout
cause remains unproven; no GPU admission follows. [Component evidence](../artifacts/verification/daytime-components-20261108/report.json).

Instrumented the software-browser checker with context-start/end and CDP timings.
The diagnostic exited1 after61.818 s,695 MB peak: document navigation/initialJS
query succeeded promptly, then WebGL2 getContext never returned. No scene checks
ran. Original failure/trace preserved under room-startup-diagnostic-20261108.
A targeted launch-setting correction now matches the existing saved-clip checker's
background/render-document settings; one CPU-only check is pending. No new physics,
optimizer, teacher query, Windows host command or GPU computation. No agents or
priority changes; old campaigns, pins and finals remain preserved.

The corrected software-browser check is admitted and running as supervisor3345541;
the existing generic watcher is active (PID3364833), with exact start-tick ownership
and a bounded review deadline. No other owned compute job is running or queued.

## 8 November 10:50 — manual room visual acceptance completed

The targeted software launch-setting check exited0 with six passed checks and
actual SwiftShader renderer. Inspected wide, glass-contact and full-fall images:
actor/fall visible through audience cutaway, first-person sensor and stand-in
labels intact. Saved pipeline-complete.json in room-renderer-settings-20261108.
One observed pass does not establish which setting caused the improvement.
Original diagnostic/startup failures remain unchanged. Cost53.622 s admitted wall,
412 MB peak; zero native physics, teacher, optimizer or hardware GPU computation.

Both owned AIRA sections are empty. The watcher already exited before the stop
request; any delivered alarm is satisfied by this review. Eight CPU component
checks passed earlier in this continuation. The prototype still needs the10Hz
perception interface and render-latency measurement; GPU monitoring/collector and
learnable baseline remain pending. No motor improvement is claimed.

## 8 November 10:58 — prospective imitation validation prepared

The room-renderer alarm was already satisfied; its accepted checks/screenshots
were not repeated. Actual Tallinn time and both owned AIRA sections were checked;
no duplicate job or agent was launched. Continued Claude's longer-fit recommendation
with a concrete saved-data split rather than restarting any completed learner.

Added deterministic whole-source splitting and streaming train-only normalization.
Three CPU tests passed: source grouping/order invariance, duplicate/gap/overlap
refusal, and validation changes cannot affect the normalizer. Test cost0.247s,
57MB peak, normal exit. The bounded data audit matched full hashes of the existing
packed arrays and30 archived source traces, then checked all6,400 episode metadata
against packed identities. Original compressed episode shards were not reread.
No labels, physical decisions, inference, optimizer updates or GPU use occurred.

Fixed salted hash ranking selected validation seeds12,13,14,15,25,37 before any
fresh fit: 1,279,500 train rows/5,118 episodes/24 sources and320,500 validation
rows/1,282 episodes/6 sources, with every condition present on each side. Fourteen
historical normalization episodes belong to validation. Saved a new train-only
normalizer, preserving the old one and all completed fits. This validation applies
only to future fresh fits and shares the expert/reference domain; no new motion
style, recovery or retrospective held-out result is claimed.

Audit exited0 normally after56.931s. Observed scope peak reached its1GiB cap;
recorded AIRA's warning. Use1.5GiB or explicit mapped-page release for a future
similar scan, not a repeat of this completed audit. Evidence:
[verified split](../artifacts/analysis/imitation-split-20261108/verified.json).
Both owned AIRA scopes and queue are empty; no watcher needed. Next: split-aware
sampling and deterministic loss reporting, then a measured cost screen before
selecting the longer MLP budget. GPU monitoring/collector remains unqualified;
old campaigns, stopped recurrent endpoint, pins and unopened finals unchanged.

## 8 November 12:09 — imitation diagnostic submitted; collector preparation advanced

User authorized continued Claude-plan preparations and launching when ready.
Checked actual Tallinn time, pause/hold, status/handoff and both host AIRA sections;
initially empty. No agents or unrelated-job changes. Continued the fresh source-split
branch and GPU collector measurements while preserving all closed campaigns.

Implemented training-only sequence routing and deterministic full-pass MLP loss
reporting (weighted action/excitation, per source and condition), with diagnostic
RNG isolation. The first test attempt expired in the queue after180s, zero work.
The next run passed4checks and exposed an overstrict exact floating-sum assertion
(~2e-16 regrouping difference). Preserved failure, corrected assertion to1e-14,
and reran only that failed check alongside2new saved-state mechanics checks; all3
passed. Batched current COM/velocity/momentum/upright/height measurements match three
saved native states within2e-5; experimental Warp refresh remains unqualified.
No physics integration, teacher calls or GPU occurred in those tests.

CPU cost/exact-restore probe COMPLETE:32timedupdates2.450s;36actual discarded updates
including two updates each before/after disk restoration. On2,000 selected rows
per partition, total loss went train0.73857→0.53469 andvalidation0.73319→0.52738.
These first-eight-episode diagnostics are NOT full validation or physical evidence.
Admitted probe scope31.988s,2GiB peak including hash/mapped data; normal exit.
Two pure loss-pass cursor/accounting tests also passed. Receipt:
artifacts/verification/imitation-baseline-cpu-20261108/verified.json.

One new daytime MLP CUDA engineering probe FAILED after1discardedupdate. Setup
synchronized host-wall block1.007s, cold update1.208s; synchronized pauses10.1ms.
Stopped at the overrun gate. No unchanged retry or production GPU admission.
Wall timing includes CPU dispatch/synchronization and is not device occupancy.
The unchanged CLI monitor remained responsive, observed0.910GB maximum and0.359GB
at the last sample; worker exit1/normal supervisor cleanup,10.663s scope wall.
Failure preserved under artifacts/verification/imitation-baseline-cuda-20261108.
This does not resolve the different Warp supervision failure.

Added one config-driven fresh-fit worker with minute-spaced atomic checkpoints and
resumable full-loss-pass cursors. Its first synthetic driver test caught a real
doubled shutdown margin (zero work at30s). Preserved failure, fixed the margin,
and confirmed continuous versus partial-loss/optimizer disk restore exactly.
That test performs6discarded tiny synthetic updates; pacing-unit comparison added2.
Total new engineering optimizer work this turn:44CPU +1GPU updates; zero physics
or teacher queries. No engineering weights enter the declared fit.

Declared and submitted fresh diagnostic MLP seed81108011,262,144fixedupdates,
train1,279,500/validation320,500rows, full losses at0/16384/65536/131072/262144.
Same MLP widths1024/256, shared action+excitation loss andAdam3e-5; stateless sampler
uses zero unnecessary context and32target frames×4windows. Six-hour-scale estimate
is from the32-update CPU timing, not a guarantee. One CPU thread,2GiB,7hworker and
8habsolute service through20:07:41 includingqueue. Initial8h watcher deadline was
rejected by its existing1h limit; original manifest preserved. Attached the unchanged
generic watcher with55minute review instead; did NOT restart or duplicate learner.

At12:08 both sections showed only this queued job, no running project computation:
human-fly-imitation-optimization-20261108, PID503726/start26345496. Watcher reviews
at13:03:31 or exit. Config artifacts/repertoire/imitation-optimization-20261108/config.json;
runtime artifacts/runtime/imitation-optimization-20261108. Queued is not started.
Only normal deadlines may restore this same endpoint's optimizer/RNG/diagnostic
cursor. No intermediate selection, motor promotion, pin/final-test opening or
old-campaign resumption. Continue batched collector preparation independently.

12:11 admission update: the same PID503726 is now the sole owned running scope;
queue empty. A periodic checkpoint and empty optimizer metrics file exist, with no
completed loss pass yet: initial full training-set diagnostics are in progress.
Ownership saved in artifacts/runtime/imitation-optimization-20261108/latest-ownership.json.
No learner restart, extra GPU use or watcher duplication.

## 8 November 13:09 — live fit reviewed; collector reset boundary checked

Actual Tallinn time13:03:46, latest messages/pause/hold/status/handoff and BOTH
AIRA sections checked. The exact CPU fit remains active, PID503726/start26345496;
no queued owned job or duplicate learner. At review31,488updates were logged;
by13:08,32,768updates/3,932,824targetframes. Full passes at0 and16,384 are complete.
At16,384 train loss(action+excitation)=0.0120645081 andvalidation=0.0119014030,
versus0.7352631974/0.7357792731 at0. Covers1,279,500train/320,500validationrows.
This is held-out-source imitation learning, not survival, balance, recovery or
checkpoint selection. Fixed262,144 endpoint unchanged; next full pass65,536.

Verified frozen source and pause hashes, loss identities/counts and an atomically
opened live periodic checkpoint: SHA05722fd64f5eab7000d6c1f34732c5e038c85238687aa5a4eccff9aaa8f13b93,
31,945,013bytes, path not replaced while hashing. This is an observed intermediate
checkpoint, NOT continuation approval or a selected model. No result/failure file
or actual service exit exists yet. One read-only audit command initially used the
wrong config key(train versus training); corrected before any mutation or review
receipt. Live evidence: artifacts/runtime/imitation-optimization-20261108/review-hour1.json.
Original watcher exited after delivery; rearmed the unchanged generic watcher as
watch2, exact owner, review14:00:27 or exit. No learner restart.

Measured cgroup at13:07:0OOM/kill events,~0.299GB anonymous and1.783GB file memory,
~7.5% recent memory-pressure stalls. Resource declaration unchanged. Evidence
cgroup-hour1.json distinguishes cache pressure from model memory; source/cache
optimizations must not modify this running fit. GPU remains unused by this fit.

Added batched_transition.finish_step for future PPO collection: snapshot actual
post-step observations/values before selective reset, zero true-terminal bootstrap,
preserve timeout bootstrap, clear recurrent actor memory only for reset worlds,
and maintain per-world episode/tick identities. Invalid inputs refuse before reset;
partial reset errors propagate for audit. Stateless critic callback only; recurrent
critic state and GPU backend/pacing remain unqualified.

Five new synthetic CPU checks passed, including an aliasing reset overwriting the
simulator-backed tensor, integration with existing GAE, world permutation/isolation,
and failure cases. Zero physical integration/model inference/optimizer/GPU work.
Normal AIRA exit0;2.492s admitted wall,283MB peak under768MiB reservation. Receipt:
artifacts/verification/batched-transition-20261108/report.json. No completed physics
or old qualification repeated. Both retained pins and unopened finals unchanged.

## 8 November 14:13 — second live fit review; bounded collector composition

Checked actual Tallinn time, latest messages, pause/hold, current status/handoff
and BOTH host AIRA running/queued sections. The same fresh CPU imitation fit is
still active, supervisor503726/start26345496. At14:02 it had58,880updates; at14:12,
65,280updates/7,839,434targetframes. No result/failure or worker exit yet. Full train
and validation passes at0/16,384 remain the latest completed measurements;65,536
is next. Fixed262,144endpoint/resources unchanged. No duplicate fit, GPU use,
physics, intermediate selection or promotion.

Verified frozen sources/pause identities, full loss file identities/counts and an
atomically opened live checkpoint: SHA04df294b5dbfa7b1420dbaa570ebfc835fb2084e987cef9d2fe91f274734252f,
31,945,013bytes, no path replacement while hashing. This is an observation, not
continuation approval. Evidence: artifacts/runtime/imitation-optimization-20261108/review-hour2.json.
Prior watcher2 exited after delivery; the existing generic watcher was rearmed as
watch3 with exact PID/startticks, next review14:57:11 or exit. No learner restart.
Final ownership receipt ownership-hour2-final.json confirms only the fit running,
queue empty and watcher3 active. Fit source hashes remain unchanged after edits.

Added human_fly/batched_collector.py for future batched PPO: preallocate bounded
rollout buffers, record action-time data before mutable backend calls, compose
actual-next-state bootstrap/selective reset with GAE, and retain per-world ticks,
episode IDs and actor memory across collection chunks. Retained tensor payload
(including memory history and final frontier) is checked before callbacks. This
budget excludes simulator/model/transient/allocator memory; aggregate runtime
monitoring is still required. Critic callback is stateless. Failures propagate
without retry, and partial physical/reset work must be audited by the future driver.

Five new synthetic CPU tests passed after normal AIRA queue admission, with
normal outer/scope exit0:2.923551s execution,304,857,088bytes peak under768MiB.
Checks cover mutable-view aliasing, terminal/timeout GAE, chunk forward continuity,
large recurrent-memory budget refusal before callbacks, invalid policy/backend
refusal and partial reset failure propagation. No physics, learned inference,
optimizer, teacher or GPU work. Receipt/source hashes:
artifacts/verification/batched-collector-20261108/report.json.

Remaining real-backend requirements are recorded in the active plan: resident
observation/reward/reset operations, shared-contact isolation, GPU/native timing
parity, reliable telemetry/pacing and complete collector+PPO throughput. Recurrent
critic/sequence updates and full simulator/RNG disk restore remain unimplemented
here. Old fits, recurrent/shallow endpoints, pins and unopened finals preserved.

## 8 November 15:02 — 65,536-update full losses improve across held-out sources

Actual Tallinn time14:57:20; checked latest messages, pause/hold/status/handoff and
BOTH host AIRA running/queued sections. The same CPU fit remains active with exact
supervisor503726/start26345496, no duplicate or queued owned learner. At14:58 it
had84,224updates; at15:01,85,632updates/10,284,518targetframes. No result/failure or
worker exit exists. Normal-deadline continuation rules unchanged; no restart.

Frozen source/pause hashes and full-loss identities/counts passed. Live checkpoint
observed through one opened inode: SHA3baa06b7c11c0e95448c4687fa7d8dc94397bbecea6992c74781a6b1a6c19e32,
31,945,077bytes, no path replacement during hash. This is neither checkpoint
selection nor continuation approval. Receipt review-hour3.json under
artifacts/runtime/imitation-optimization-20261108. Watcher3 exited after delivery;
rearmed unchanged generic watcher4, exact PID/startticks,15:53:13 or exit. Final
ownership-hour3-final.json confirms only fit running, queue empty, watcher4 active.

Full passes at65,536 now complete: train1,279,500rows loss0.00677603005 and
validation320,500rows loss0.00688012276. At16,384:0.01206450812/0.01190140296.
Relative reductions43.835%/42.191%. Every held-out source improves (six trajectories,
40.36–44.38%); every validation collection condition improves (40.99–44.60%).
Wind remains hardest:0.01079814893 versus calm0.00443471189. Training/validation
remain close at these measured points. The fresh fit was not converged at16,384;
this supports the optimization-budget diagnostic. It does not establish physical
stability, data-dose gains, independent motion styles or a selected controller.
Fixed262,144endpoint unchanged; next full pass131,072. Old campaigns/pins/finals intact.

Added saved-report-only summarize_imitation_losses: checks predeclared full passes,
config/split/partition identities, all source/condition counts and finite metrics;
never loads weights or selects a checkpoint. New output only. Bounded CPU job
rendered through65536 once; inspected actual losses.png (aggregate log curves,
six paired source curves, four condition bars). Normal outer/AIRA exit0,4.716623s
execution,384MiB cgroup peak (cap reached); largest processRSS88,592,384bytes.
Console reports containment=enforced and scope-integrity=unverified; receipt keeps
that distinction. Future comparable renders should reserve512MiB. No rerun needed.
Zero physics/inference/optimizer/teacher/GPU work in this analysis. Outputs and
source/input hashes: artifacts/analysis/imitation-losses-20261108/through-65536/
report.json, losses.png and inspection.json. No new GPU path admitted; real backend
parity/telemetry/pacing and end-to-end PPO throughput remain outstanding.

## 8 November 16:00 — fourth live fit review; resident reset bookkeeping checked

Actual Tallinn time15:53:22. Latest messages/pause/hold/status/handoff and BOTH
host AIRA running/queued sections checked. Existing CPU fit still active, exact
supervisor503726/start26345496; no result/failure or exit. At15:54,109,056updates;
at15:59,111,360updates/13,370,289targetframes. Latest complete full passes remain
0/16,384/65,536; no new loss curve or physical result claimed. Next131,072.

Frozen source/pause hashes and saved full-loss identities/counts passed. Atomically
opened checkpoint SHA d1c20a0820cb3594e2f9dfc8ca0e86202a5f066cc7c6684419ac88d27beecc88,
31,945,077bytes; no path replacement while hashing. Observation only, no checkpoint
selection or continuation approval. Receipt review-hour4.json in runtime directory.
Prior watcher4 exited; same generic watcher rearmed aswatch5, exact PID/startticks,
review16:49:47 or exit. No learner restart. ownership-hour4-final.json confirms
only fit running, queueempty, watcher5 active and frozen source/pause hashes intact.

Read-only cgroup audit cgroup-hour4.json:0OOM/kill,0.300638GBanon/1.780601GBfile;
60sCPUpressure14.06%,memory6.39%,I/O5.39%. io.stat unavailable; initial read failed
before writing, corrected to preserve missing counters asnull. Resources unchanged.
The cap peak includes mapped-file cache; do not equate it with model heap or claim
all runtime slowdown is attributable to memory from these counters alone.

Inspected installed pinned Warp3.17 reset_data source: worldzero reset clears
sharednacon; cleared contact slots receive ownerzero. Added batched_reset tensor
bookkeeping for future resident backend: schema/indices/layout/selected-template
validation, planned-payload guard, snapshot selected rows before mutation, upstream
reset callback then template restoration and shared owner/count restoration. Existing
holes stayinvalid; removed contacts become-1 until collision rebuild; otherworlds
remain assigned. No bulk CPU array download. Scalar predicates may synchronize.
The caller must supply schema-declared worldfields and ordered stream semantics;
callback failure propagates as partial work, with no automatic reset retry.

Four new synthetic CPUtests passed: worldzero/sharedcount/hole/unaffectedowner case,
aliased-template swaps, invalid/overbudget refusals, emptyselection and partial
callback failure. Normal AIRA/outerexit0,2.718817s,406,302,720bytes peak under768MiB.
Zero physicaldecisions/inference/optimizer/teacher/GPU. Receipt and sourcehashes:
artifacts/verification/batched-reset-20261108/report.json (includes inspected Warp
source hash; does not imply Warp was executed). Actual Warp adapter/contactpayload
isolation/nativeGPUparity/streamordering/pacing remain unqualified. No training
source edits, old campaign revival, pin changes or final-test access.

## 8 November 16:55 — halfway full evaluation completed, held-out loss improves again

Checked actualTallinn time16:49:54, latestmessages, pause/hold/status/handoff and
BOTH hostAIRA sections. The same freshCPUMLP remains active, exact supervisor
503726/start26345496; no result/failure or actual workerexit. Initially131,072updates
with full training loss saved and validation still running; allowed that existing
pass tofinish, never repeated inference. At16:52 both full passes complete and
optimization resumed. At16:54,132,352updates/15,893,744targetframes. Only thefit
running, queueempty; noGPU/newphysics/duplicate learner or selection.

Source/pause hashes and saved full-pass identities/counts passed. Atomically opened
live checkpoint SHAfd0f9338276f08424881c5c6527da734110f8ad00d60b10ced276367b3a47016,
31,946,293bytes, no path replacement. Observation only, not continuation approval.
Receipt review-hour5.json under artifacts/runtime/imitation-optimization-20261108.
Previouswatch5 inactive afterdelivery; rearmed unchangedgenericwatch6 with exact
PID/startticks, review17:45:34 or exit. Finalownership-hour5-final.json preserves
actualscope/watchstate, unchangedsource/pausehashes and complete lossfilelisting.

At131,072, fulltrain loss0.00563936366721613 on1,279,500rows; fullvalidation
0.0058416500542228305 on320,500rows. Versus65,536:train16.7748% lower,validation
15.0938% lower. Allsix held-outtrajectories improve14.16–16.21%; allfourconditions
13.67–15.81%. Wind remains hardest (~0.0091334) versus calm~0.0038283. These are
expert-state imitation losses, not balance, independent movement-style generalization,
a data-size effect or selectedactor. Fixed262,144updates unchanged; no earlystop or
intermediate evaluation. Earlier16,384budget did not establish convergence here.

Reused the saved-report summarizer with NEW through-131072 output; no oldsummary
rerun or weights loaded. Validated completepredeclaredpass/config/split/partition/
group identities and counts. CPU512MiB, normalAIRA/outerexit0,1.539329s execution,
122,368,000bytes peak. Inspected actual losses.png: four fixedfull-loss points,
six pairedsource curves and four conditionbars. Left100k/120kticks crowded; exact
update values inreport; no missingdata. Zero analysisphysics/inference/optimizer/
teacher/GPU. Artifacts: artifacts/analysis/imitation-losses-20261108/through-131072/
report.json,losses.png,inspection.json. New result retained alongside previousplots.
GPUbackend parity/telemetry/pacing remain unqualified; CPUcomponent checks reused,
not repeated. Pins/finals/closedcampaigns and the currentfit's resources unchanged.

## 8 November 17:52 — fit remains active; continuation report aggregation prepared

ActualTallinn time17:45:41; latestmessages/pause/hold/status/handoff and BOTH owned
AIRA sections checked. The same CPUfit remains active, exact503726/start26345496,
with no result/failure or actual exit. At17:47,153,856updates; at17:51,155,648updates/
18,691,894targetframes. Latestfull measurements remain131,072; no repeatedplot,
evaluation or new physicalresult. Fixed262,144 endpoint/resources unchanged.

Source/pause hashes and all completepass identities/counts verified. Livecheckpoint
observed atomically: SHAaf04e39ed4e137e7f5bad07ba8d3271ab1faa61e5a252ce7eef793ca7f5154bc,
31,945,077bytes, no replacement duringhash. Observation only, no selection/resume
approval. Receipt review-hour6.json under artifacts/runtime/imitation-optimization-20261108.
Previouswatch6 inactive afterdelivery; genericwatch7 rearmed with exactowner,
review18:42:03 or exit. Finalownership-hour6-final.json: onlyfitrunning, queueempty,
watch7active, frozen source/pause identities unchanged. No learner restart or GPU.

Preparation found a reporting incompatibility with normal-deadline continuation:
the driver saves newpasses in the NEW output and skips completedoldpasses, but
summarize_imitation_losses previously accepted only one directory. It now accepts
repeated --input directories, requiring exactlyone file per declared update and
partition. Existing config/partition/group/count checks apply across all segments;
missing, duplicate(even identical), or mismatched reports refuse. No implicit
precedence, copying oldreports, re-evaluation or model loading. Training sources
remain sealed and untouched. Actualexit/checkpoint admission remains a separate
required check before any continuation; none has been authorized by this live audit.

Three new synthetic saved-report tests passed in bounded CPUAIRA, normalouter/scope
exit0: disjoint input/provenance/nonmutation, missingoridenticalduplicate refusal,
and changed latersegment modelidentity/groupcount refusal.0.081067s execution,
14,336,000bytes cgrouppeak; largestprocessRSS20,856,832bytes (distinctmeasurements),
128MiBreservation. Zero physics/inference/optimizer/teacher/GPU/plotrenders. Receipt:
artifacts/verification/imitation-summary-segments-20261108/report.json. No existing
summary rerun. Currentlosses remain0.0056394train/0.0058417validation at131,072.
GPUbackend parity/pacing/monitoring still outstanding; pins/finals/closedcampaigns
preserved. Next fullmeasurement is fixedendpoint262,144.

## 8 November 18:45 — live fit checked near worker deadline; continuation prepared only

ActualTallinn time18:42:14; latestmessages/pause/hold/status/handoff and BOTH owned
AIRA sections checked. The sole owned CPUfit is still active, exact503726/start26345496;
noresult/failure/actualexit. At18:43,177,152updates; at18:44,177,920updates and
21,365,300targetframes. Latestfullpasses remain0/16,384/65,536/131,072. Fixedendpoint
262,144 unchanged; no intermediate selection, repeated fullpass or plot. Live scope
cumulative cost18:44:11,304.404CPU seconds,23,824seconds age including admission,
2,147,491,840bytes observedpeak (mappedfilecache included),zeroVRAMreservation.
These are live counters, not completed-job costs.

Frozen sources/pause and fullpass identities/counts passed. Livecheckpoint opened
atomically: SHAa1d0f14ac94f72968ae10538b3aafb77097540eee8ce7a687e528220d2c9432a,
31,945,077bytes, no replacement duringhash. Observationonly, noresumeapproval.
Receipt review-hour7.json in artifacts/runtime/imitation-optimization-20261108.
Previouswatch7 inactive afterdelivery; genericwatch8 rearmed exactPID/startticks,
review19:38:11 or actualexit. Finalownership-hour7-final.json confirms onlyfitrunning,
queueempty, watch8active and source/pause hashes unchanged. No duplicate/noGPU.

Read the sealeddriver's existing deadline/checkpoint/resume guards and verified
both declared integration/driver qualification receipts byhash; no passed test
repeated. Prepared continuation-readiness.json with exact sameconfig/NEWsegment2
resume arguments, runtime limits and required oldjobexit/checkpoint checks. It is
explicitly not approved/launched: currentworker still running. Its7h deadline is
approaching; the watcher catchesactualexit. A verified ordinarydeadline alone may
restore sameoptimizer/RNG/diagnosticcursor to samefixedendpoint, using a newly
computed absolute service deadline. Failed/signalled/missingresult cannot resume.
Source/pin/finaltest state and closedcampaigns unchanged. No new physics, teacher,
optimizer test, rendering or GPU work during this review; only the existing fit
continued its declared updates. GPUbackend parity/monitoring/pacing remain pending.

## 8 November 19:16 — verified ordinary deadline; same endpoint resumed in segment2

ActualTallinn time19:09:38; latestmessages/pause/hold/status/handoff and BOTH AIRA
sections checked. Original service inactive, MainPID0, Resultsuccess/ExecMainStatus0;
AIRA scopeempty and normalexit0. No otherownedrunning/queued jobs. Actualresult
complete:false, reason:ordinary-deadline,188,574updates/22,643,366targetframes,
elapsed25,185.407s. ParentAIRAwall25,194.844s,CPUuser6,679.383s+system5,248.832s=
11,928.215s; peakcgroup2,147,491,840bytes (largestprocessrusage2,596,286,464bytes is
separate accounting). No failure, signalledexit or fabricated completion.

Bounded CPU checkpointaudit passed: finalSHA6ba39e4f5d7af2ca3d6877174d7a3da57b72ddaa015e1122fd0cc657cc226daa,
matchingconfig/source/pause/split identities,29finite checkpointtensors, optimizer
stepcounts188574, CPUgenerator/torchRNGstates, targetframecounter, completeddiagnostics
and all eightfullpassfiles. Active diagnosticcursornull. Bothretainedpinmanifest/
checkpoint hashes match. Existing CPUintegration/driverexactresume receipts verified
and reused, no repeated qualification. No modelconstruction/inference/update/
physics/GPU duringaudit. AuditnormalAIRA/outerexit0,2.443997s,406,061,056bytespeak
under1GiB. Checker importpath was made explicit while the audit was stillqueued.
Artifacts in originalruntime:exit-checkpoint-audit.json,exit-verified.json and
exit-audit-evidence.json (checker/console/scope/receipt hashes). Exit-verified bytes
referenced by launchrequest remain unchanged. Oldsegment1 output/passedplots intact.

Immediately beforelaunch bothownedAIRA sections empty, oldserviceinactive andoldPID
gone; noexistingsegment2output. Launched SAME fixedendpoint CPUcontinuation using
unchangedconfig and --resume segment1/checkpoint.pt, NEWsegment2 output. No fresh
claim/initialization, failedactor or extraexperiment. Remainingatlaunch73,570updates.
Sameone-thread/2GiB/7hworker/25230sAIRA, NEW8habsolute service bound
2026-11-09T03:13:23.087936+02:00 with45sadmissionmargin. CPUonly, noGPU. Runtime:
artifacts/runtime/imitation-optimization-segment2-20261108; service
human-fly-imitation-optimization-segment2-20261108, PID3949868/start28899623.
Exactownergenericwatch1 attached, review20:08:23 or actualexit. Originaljobalarms
are now satisfied and must never create anothercontinuation while segment2 ownsit.

Initiallyqueued19:13, then actualAIRAadmission verified19:14:56. Soleownedrunning
scope, queueempty; logs189,184updates/22,716,844targetframes with noresult/failure.
This confirms restoredcounterprogress beyond188,574; source/pausehashesunchanged.
No completedlossfiles copiedorregenerated insegment2. admission-review.json records
actualstate. Atfixedendpoint finalfullpasses262144will be new; savedsummary must
combine --input segment1 --input segment2 into NEWoutput, preservingold evidence.
No modelpromotion/pin/finaltestchange or oldcampaignrevival. GPUpreparation remains
unqualified; this continuation grants no newGPU path.


## 8 November 2026, 20:12 — continued diagnostic fit reviewed

Actual Tallinn20:11:52. Latest user authorization unchanged; work pause archived,
GPU hold released but no new GPU path qualified. BOTH host AIRA sections checked:
sole owned running scope is imitation-optimization-segment2, supervisor3949868/
start28899623; owned queue empty. Actual systemd active/running, not a completed
exit. No result/failure or final full-loss reports yet. Console contains initial
memory-admission wait only; no worker failure. Logged219648updates/26376355targetframes,
42496updates remaining to fixed262144. No extra fit, duplicate continuation,
teacher/native physics, GPU use or model selection.

Source/config/pause identities, segment1 finalcheckpoint and all eight completed
fullpass files match their exit audit. Both pin manifests unchanged. Live segment2
checkpoint SHA d9843aed719184d783c2b5e2d278a8ddc1d3c5a7fb94c726b3980bda712f7548
is an atomic observation only, not exit verification/resume authorization. Actual
cumulative CPU1714.147551s, supervisor age3509s, cgrouppeak2147487744bytes, GPU
reservation0. No resource or queue-priority changes. Evidence:
artifacts/runtime/imitation-optimization-segment2-20261108/review-hour1.json.

Generic watcher1 delivered20:08 review and is inactive/success. Rearmed same generic
watcher as watch2, exactPID/startticks and pause/message hashes verified by dryrun;
next review21:06:52 or earlier actual exit. manifest-hour2.json and
watch-hour2-armed.json preserve ownership. This adds no worker or training stage.
At actual fixed completion verify final checkpoint, normal AIRA/systemd exit and
both262144 fullpasses; only then run NEW through-262144 saved analysis over disjoint
segment1+segment2 inputs and inspect its plot. Prior analyses/qualifications remain
complete and were not repeated. GPU backend/telemetry/pacing work remains pending;
the unchanged failed CUDA probe is not retried. Closed campaigns/finals untouched.


## 8 November 2026, 21:08 — fixed CPU fit at 93.5%

At actual Tallinn21:07:44, checked latest authorization, unchanged pause/hold,
status/handoff and BOTH host AIRA sections. Same segment2 supervisor3949868 /
start28899623 is the sole owned running job; owned queue empty. Logged244992
updates /29419751targetframes, leaving17152updates to the fixed262144 endpoint.
No result/failure/final-loss reports; scope.json remains empty while active.
Systemd active/running is not a normal exit. Console has only the original
admission wait; no new worker error. No duplicate fit, extra updates or GPU.

Source/config/pause hashes, segment1 checkpoint and all eight full-loss reports
match the exit audit; both pin manifests unchanged. Atomic live-checkpoint SHA
b5cc215d6d6ff04fba898dc8e2b7be8aa0ded6fbb72c16043da43262a5d32a77
is recorded only as an observation. Segment2 cumulative CPU3113.150599s,
supervisor age6860s, cgrouppeak2147487744bytes, GPUreservation0. Receipt:
artifacts/runtime/imitation-optimization-segment2-20261108/review-hour2.json.
Watcher2 delivered review and exited normally; watcher3 now monitors the same
PID/startticks through22:02:44 or earlier exit, with matched pause/message hashes.

Final full evaluations and saved through-262144 analysis remain pending. No
premature summary, repeated qualifications or physical evaluation. Last full
held-out loss remains0.00584165 at131072; no recovery claim. GPU backend parity,
telemetry and pacing remain unqualified; failed CUDA probe not retried. Current
prepared collector/reset components and historical outputs preserved. Next action
on actual completion: verify normal exit/final state and both complete fullpasses,
then use the existing disjoint-input summary once and inspect its actual plot.


## 8 November 2026, 21:59 — fixed imitation endpoint completed and verified

Actual21:46 service check confirmed segment2 complete at262144updates and31478817
targetframes. Result reason fixed-endpoint, all ten full diagnostics finished,
activecursor null; no failure or pending checkpoint. Actual AIRAexit0/normal,
systemdinactive/success/MainPID0, supervisor3949868 gone and watcher3 inactive.
Both owned AIRA sections empty before artifact audit. No further training,
segment3, extra updates, teacher queries, physical decisions or GPU use.

Finalcheckpoint5d58c0fe3df89d2327d8975319bfe16f5fed8e35c40fcd93b2bf5512f3fe84aa.
Final audit queued within600s absolute, eventually admitted and passed with normal
outer/AIRAexit0:2.068066s,CPU1.405068s,cgrouppeak421724160bytes under1GiB. Verified
config/source/pause/split/qualification hashes, final checkpoint SHA, finite tensors,
optimizersteps262144, CPU RNG states, exact final counters/diagnosticcursor, all ten
full report identities/counts across both segments, preserved segment1 checkpoint/
eight prior fullpasses, BOTH actual pinnedcheckpoint and manifest hashes. No model
construction/inference/optimizer or repeated loss pass. Receipt in segment2runtime:
exit-checkpoint-audit.json; exit-verified.json binds it to host-exit-review.json,
actual audit exits/console/checker hashes and empty ownedsections at21:57.

Segment2 actualcost9185.498762s admittedwall,4238.707425CPU seconds,
cgrouppeak2147487744bytes; rusage largestprocess2922930176bytes is a distinct
accounting measure, preserved separately. Workerelapsed9182.701045s. Combined
segments:34380.342798s admittedwall (9.55h),16166.922762CPU seconds (4.49h),
excluding queue waits and separate audits. No resource or priority changes.

Final fulltrain loss0.00460205253, validation0.00488806569 on1279500/320500rows.
Compared with131072, reductions18.4%/16.3%; compared with16384,61.9%/58.9%.
All six heldoutsource losses improve14.96–17.89% sincehalfway; fourconditions
13.94–19.55%. Wind0.00786021 versuscalm0.00308004 remains hardest. This supports
optimization insufficiency at the earlier fixed budget, not convergence, data-dose
benefit, independent movement-style generalization or physical recovery. No model
selection/promotion; fixedendpoint remainsclosed.

At21:57 submitted final saved-report analysis under512MiB/90s AIRA/600s absolute,
NEWthrough-262144 output, unchanged tool with disjoint segment1+segment2 inputs.
At21:58 only this jobqueued, supervisor2830241; no trainingjob. Actual report/plot
and inspection stillpending; do not duplicate or claim queue admission as success.
Old summaries/pins/finals/closed campaigns preserved. GPUbackend parity, monitoring
and pacing stillpending; failed CUDAprobe not retried. Next research priority stays
a real batched baseline path, not another automatic imitation extension.


### 22:00 — final saved analysis and visual inspection complete

Summary admitted and exited normally, outer/AIRA0,1.122121s execution,
CPU0.896091s,cgrouppeak100147200bytes under512MiB. Saved reports only: no model
load, new evaluation, optimizer, teacher, physics or GPU. NEWthrough-262144/report.json
and losses.png created once; input hashes rechecked. Actual plot inspected: all
five declared train/validation points, six downward heldoutsource lines, four
condition pairs with windlargest, readable axes/legends and explicit one-seed /
no-physical-evaluation title. PlotSHA116c8e0268cd5206d42938b7974a157837e8e4e07a980ae7cbd8e329a0d09105.
Inspection receipt artifacts/analysis/imitation-losses-20261108/through-262144/
inspection.json binds actualreport/plot/console/scope and final ownership.
BOTH owned AIRA sections empty at closeout. This diagnostic and all its alarms are
closed; no watcher rearmed and no segment3. Passed checks/oldplots were not repeated.
Status/handoff/Claudeplan updated with the measured conclusion and next priority:
real batched backend plus reliable telemetry/parity/full-loop cost, not an automatic
longerfit or physicalpromotion. All historical failures, both pins/finals preserved.


## 9 November 2026, 00:45 — GPU backend milestones and precision failure audit

At00:30 actualTallinn time, read AGENTS/status/handoff/progress/designreset/active
Claudeplan, checked releasedholds and BOTH hostAIRA sections empty. No agents or
closedfit resumed. Existing failurebytes/pins/finals preserved. New night GPU work
used unchanged runtime --gpu unpaced, solecompute lock, whole-device7GBwatchdog /
8GBcap,3s telemetrydeadline and ownedprocess cleanup. No Windows commands.

Added optional exclusive NVML ABI-call tracing (default unchanged). Two new CPU
trace tests and four directly affected reader regressions passed:1.623s/17.1MBpeak.
Existing physics/learner checks were not repeated. New cache-only diagnostic ran
32cycles/1024worlds withphase logs for allocation/refresh/sync/interop/release,
zero integration or inference. Complete normalexit0:22.210102sadmittedwall,
10.792979CPU seconds,2.605GBhostpeak,2.270GBdevicepeak. All87memoryqueries returned,
max31.6503ms;86loggedsamples/maxgap0.304117s. Integrationstate unchanged. This
isolates one workload but does not resolve the old full-physics timeout. Receipt
artifacts/verification/warp-telemetry-trace-20261109/review.json. Its sealed ops
spec remains unchanged; nextreset method is a separate opsfile.

Implemented ResidentResetBank Warp/Torch adapter using schema-declared worldfields,
zero-copy views, explicit cross-library sync and latched failure. Three new CPU
mockchecks passed:2.973077s/464.675MBpeak. Actual4world GPUqualification then passed:
all150worldfields exact after restoringworlds0/2, worlds1/3 unchanged,12unaffected
contacts across15payloadfields preserved, contactrebuildvalid. Exactly8 attempted /
completedGPUsubsteps, zero nativeintegration/inference/optimizer. Normalexit0,
8.183887swall/5.734586sCPU,1.428GBhost/0.755GBdevicepeak. Evidence under
artifacts/verification/warp-resident-reset-20261109/gpu/verified.json. No sustained
collector/large-worldtelemetry or daytime admission follows.

New GPUfeature qualification on four worlds from three savedengineeringstates
FAILED:58/9216normalized observations outside unchanged2e-5abs/relative tolerance,
max4.8428774e-5. Allviolations actuatorlength. Worker/AIRAexit1; runtimefinished
reasoncompleted/returncode1 is normalcleanup of failure, not a pass. No native/GPU
integration or inference/optimizer. Actualwall12.531687s/CPU8.411005s,
hostpeak1.668GB/devicepeak0.770GB. Full comparisonarrays saved before assertions;
originalfailure preserved. No automaticGPUretry or tolerance change.

CPU-only saved-output precisionaudit completed normally:3.081391s/CPU2.334762s,
674.427MBpeak. Six native derived-cache refreshes, zero integration. Recomputed
native referenceexactly matches savedexpected; float32input rounding stillleaves
58violations. Normalizedlengtherror corresponds to~0.969micrometres. Allother
observationgroups and sixmechanicsoutputs satisfy existingpointwise tolerance
in saveddata. The failedjob's later exactstate-nonmutation assertion was never
reached; no claim itpassed. Artifacts precision-audit.json/arrays and failure-audit.json
under artifacts/verification/warp-observation-parity-20261109. This points to cache
precision, not an actorfailure, and does not justify silently moving the gate.

At00:44 BOTH ownedAIRA sections empty; GPUprocessquery empty, wholedevice~0.359GB
baseline. Both retained actualcheckpointandmanifest hashes verified. All newjob
scopes/consoles/runtime traces/inputhashes/costs saved. Console scope-integrity is
unverified for GPUjobs while containment enforced; preserved without overclaiming.
Next: trace actuator-length arithmetic / justifyphysicalprecision budget before a
newrecheck, then realcollector and sustainedintegration telemetry/throughput.
No learner launched, no completedbenchmark rerun, no policy promotion.

## 9 November 2026, 02:00 — tendon attribution and resident collector implementation

Continued after the user's explicit request. At01:43/01:46 Tallinn, checked
released holds, current status/handoff and both owned AIRA sections empty. No
agents or old campaign resumed. All GPU work uses the existing night runtime,
NVML call trace, allocator limits, whole-device7GB watchdog/8GB cap and owned
cleanup. No Windows host calls or queue priority changes.

Tendon attribution completed normally: three previously saved engineering states,
zero integration/inference/optimizer. Saved previously unavailable raw GPU site,
geometry and tendon caches. Native tendon evaluation with GPU geometry reduced
RMS length error from0.171 to0.051 micrometres; raw maximum0.975 micrometres before
substitution, residual maximum0.529 micrometres after geometry/parameter rounding.
This localizes a substantial geometry contribution but does not prove identical
wrapping arithmetic. Integration state was exactly unchanged. Wall15.652219s,
CPU9.598776s, hostpeak1,901,957,120bytes, devicepeak700,846,080bytes. Evidence:
artifacts/verification/warp-tendon-attribution-20261109/review.json.

Original strict observation qualification remains FAILED, with unchanged bytes.
Declared a separate engineering precision contract before seeing new poses:
raw muscle length absolute error <=10 micrometres AND normalized length error
<=0.0005; all other fields retain2e-5abs/relative tolerance. This is0.05% of the
historical0.02m normalization scale, an explicit approximation budget rather than
a numerical theorem or demonstrated controller robustness. Tested28 new archived
fitting-reference poses, seven TRAIN_IDS clips at fractions.10/.35/.60/.85.
Passed: raw maximum0.785333micrometres; normalizedmaximum3.817864e-5; commands and
integration state exact. Eight entries would still fail the original strict gate;
the original result is not relabelled. No integration, teacher, inference or fit.
Wall12.594253s/CPU7.812224s/hostpeak2,522,238,976bytes/devicepeak803,606,528bytes.
artifacts/verification/warp-feature-precision-20261109/verified.json binds the
prospective specification, code, outputs and actual normal runtime/AIRAexit0.

Implemented WarpTaskBackend and BatchedFalls: resident observations/mechanics,
existing task reward, 20ms native fall sampling with integer dwell ticks, actual
next-state values before resets, per-world boundaries, selective resident resets,
explicit cross-library synchronization and failure latching. Physics counters
separate attempted and synchronized completed world-substeps. This first adapter
accepts actual700-muscle excitations, fixed commands and calm templates only.
No new imitation reward, perturbations, learner or full disk-resume claim.
Six new CPU tests passed:4.202838s/CPU1.863579s/348,577,792bytespeak. Static review
then found occupied out-of-range contact owners were silently ignored; added
refusal plus one new test and reran three affected regressions. Passed2.643086s/
CPU1.464839s/280,801,280bytespeak. Original six-test source receipts preserved.
Zero physical steps/inference/optimizer. CPU verified.json under
artifacts/verification/warp-task-backend-20261109.

One bounded actual collector check now queued under human-fly-warp-task-backend-
20261109: four worlds, three decisions each, constant0.1 excitations, horizons
1/2/3/4, exactly120GPU substeps maximum, no native steps/learned inference/optimizer.
CPU3GiB/VRAM2GiB,180worker/210AIRA/600absolute queue+execution. Code checks exact
prerequisite receipts before work. Runtime/output roots share warp-task-backend-
20261109. Do not infer success or launch another instance from this pending entry.

02:04 closeout: actual collector check PASSED, outer/AIRA/runtimeexit0. Exactly
120GPU substeps completed/attempted; reset sequence[0],[0,1],[0,2], final ticks
[0,1,0,3] and episode IDs[3,1,1,0]. Actual-next values captured before reset;
untouched worlds and selected restored integration fields exact. No unexpected
fall, nonfinite state, capacity overflow or clock fault. Collector portion
1.659559s for12world-decisions, including frequent resets; not a sustained scale
benchmark. Full admittedwall12.059469s, CPU7.407663s, hostpeak2,175,033,344bytes,
devicepeak784,732,160bytes; no learned inference/teacher/optimizer/native steps.
Receipt artifacts/verification/warp-task-backend-20261109/gpu/verified.json binds
actual source/report/rollout/runtime/exit identities. Source hash checks passed.
Original strict failure audit bytes remain unchanged; both actual retained
checkpoints and manifests hash-match. Both owned AIRA running/queued sections
empty; GPU compute-process list empty, device baseline~359MB. Containment enforced;
GPU console scope-integrity remains reported unverified, not silently upgraded.

Next is sustained complete collector telemetry/throughput, followed by explicit
imitation+task/PPO integration. Review found two important upcoming interfaces:
BC expects raw input and its train-only normalization (clamped variance), while
this engineering backend uses the historical normalized fixture. Do not normalize
twice or reuse overlapping normalization for a held-out study. PPO must retain
138-dimensional sampled group likelihoods, not treat700 duplicated muscles as
independent actions. These are recorded in the active plan, not claimed implemented.
No model promotion, closed campaign resurrection, or final-test opening.


## 9 November 2026, 08:16 — overnight batch closed

Processed the08:15 alarm at08:15:16 Europe/Tallinn. Checked latest handoff/status,
released pause/hold markers and BOTH host AIRA sections. Rechecked at08:16:02:
no owned running scopes, no queued requests, no running Human Fly user service,
and no GPU compute processes. Nothing needed stopping or a new checkpoint; all
owned GPU allocations were already released. No new experiment launched, no
unrelated job touched and no queue priority changed. Closed before08:25/08:30.
Receipt: artifacts/runtime/overnight-closeout-20261109.json.

Night results are unchanged from their measured receipts:1024-world cache-only
telemetry passed; resident reset isolation passed; original strict feature parity
FAILED and its failure bytes remain intact; tendon attribution completed; the
separately declared physical precision contract passed28 fitting poses; four-world
resident collector integration passed120GPU substeps. Total GPU physical work
was128world-substeps including the earlier8 reset-check substeps. No learned
inference, teacher calls, native integration or optimizer work in those GPU jobs.
The six GPU-job scope receipts total83.231617s admitted wall/49.757233s CPU,
excluding queue waits and separate CPU tests/audits; scope details and hashes are
in the closeout receipt. These are engineering milestones, not learned stability.

Actual retained checkpoint and manifest hashes match. Original feature-failure
audit sources remain byte-identical; final tests and closed campaigns unchanged.
Next: sustained complete collector throughput and full-physics telemetry, exact
train-only BC normalization and138-group action likelihood interface, then
perturbations/imitation-plus-task reward/full-state resume and batched PPO.
No production learner or new daytime GPU path is admitted. Existing authorization
for modest CPU/light-GPU work and ordinary rendering remains; separately qualified
heavy daytime work still requires synchronized5ms work/10ms pauses and its caps.
This shutdown does not revoke that authorization and launches no daytime job.


## 9 November 2026, 14:01 onward — knowledge committed for Claude handoff

The user requested a write-up and commit of all current session knowledge so
Claude can take over. Rechecked BOTH host AIRA sections: no owned running scopes
or queued requests. No new experiment, test replay or GPU job launched. Existing
working tree was clean at the start of documentation work.

Created docs/handoff-to-claude-20261109.md: measured learning/physical outcomes,
closed campaigns, GPU scaling partial failures, the explicitly changed precision
contract, actual small collector qualification, code map, normalization/action/
reset pitfalls, operating limits, game slice and remaining work. Corrected stale
historical GPU-unqualified statements in status to distinguish earlier CPU tests
from the later small GPU qualification. No new learning or robustness claim.

Copied Claude's original scratch plan byte-for-byte into docs/archive/claude-gpu-
baseline-plan-20261108.md for durable version control. Added tracked local evidence
index docs/handoff-evidence-20261109.json with hashes/sizes of key existing receipts,
checkpoint pins, final diagnostic checkpoint and body. Large artifacts remain
local/gitignored; a clone alone is not a full data/environment transfer.

Created ops/agent-handoff.md and updated status/current handoff: Codex autonomous
and scheduled continuations are on hold until explicit user return of ownership.
This avoids competing with Claude and does not revoke Claude's existing project
work authorization. Timers were not disabled; stale messages must respect the
ownership hold. No active job needed stopping. Both retained checkpoint hashes
were checked while indexing evidence; pins/finals and original failures preserved.

## 11 November 2026, 12:30 — GPU night pipeline ready (Claude)

Daytime CPU preparation for the 12 November 01:00–08:00 GPU window is complete;
details, tier decision and baselines in `docs/gpu-night-plan-20261112.md`
("Decision and daytime results"). Tier T1: Warp tracker PPO from graph-bal2x with
zero-initialised reference inputs. Every stage of the orchestrator's CPU dry run
completed, gates through to native checkpoint evaluation. The zero-tracker native baseline completes 4 of 25 training-bank starts
and 2 of 13 development starts (teacher walk 100%, no falls, mean marker error
0.20–0.22 m). Added an absolute deadline fixed before aira admission, one
restart at half rate, and T1 VRAM headroom. Results of experiments earlier in
the day (head cost, adaptive curriculum, clip probe) are in
`docs/claude-results-20261109.md` §11–13.

## 12 November 2026, 07:52 — GPU night: T1 motion tracker negative (Claude)

- **Start problems:** the GPU run started at 01:19, not 01:00. There were two
  failures at start-up: no `aira` on the unit's PATH, and `LD_LIBRARY_PATH`
  not set. After that, two out-of-memory failures in the first actor update
  (minibatch 4,096 against the 2 GB PyTorch cap) moved the main start to
  01:56. Fixes are in commits e3438d7 and d657465.
- **The run:** the main T1 tracker ran 5.5 h at 512 worlds, 18.7M decisions,
  peak VRAM 3.75 GB. The GPU was released at 07:29.
- **Results:** no save beats the zero baseline on the development bank. At
  04:38 I raised the rate to 3e-6 with the reference layer at ×100; after
  that the student lost the teacher walk.
- **Outcome:** nothing is adopted. Details are in
  `docs/gpu-night-plan-20261112.md` under "Night results", and in
  `docs/claude-results-20261109.md` §14.

## 12 November 2026, 14:30 — tracker diagnosis; second tracker night prepared (Claude)

- **Diagnosis (results doc, end of §12):** the clip references are
  ground-consistent to within 1–2 cm. dance_steps is the exception: it floats
  up to 7 cm and sinks up to 9 cm into the floor. Floating does not predict
  tracking loss, so the T1 failure is a learning problem. The earlier
  "250–550 N missing root force" claim is withdrawn: that audit had no foot
  contacts.
- **Night 13 November (`docs/gpu-night-plan-20261113.md`):**
  - The run resumes from the 12 November iteration-553 state.
  - The base rate stays at 1e-6; only the reference layer is raised, to ×300.
  - dance_steps is excluded.
  - New guards: teacher-walk rollback (dry-run tested) and out-of-memory
    restarts that halve the minibatch. An actor smoke stage runs first.
- **Status:** the `hf-night-20261113` user unit is launched and waits for
  01:00. Session check-ins are at 01:13, 02:47, 04:41 and 07:53.

## 13 November 2026, 14:40 — power cut ended the night; third tracker night prepared (Claude)

- **Night 13 November:**
  - The main run started at 01:17 from iteration 553, after 16 minutes
    queued for memory admission.
  - A power cut at 01:43 ended it; the machine came back at 13:05.
  - Before the cut, the reference layer at ×300, with the base rate held at
    1e-6, made the training teacher walk collapse within 15 minutes
    (lost episodes 3 % → 82 %).
  - The one save (598) completed 4/25 on the training bank against 2/25 for
    the seed. Development is within noise. Not adopted.
- **Diagnosis (results §15):** the update's direction breaks the walk, not
  the size of the weights.
  - Random reference weights at two to four times the learned size are
    harmless.
  - The learned update degrades the walk, and its reverse makes the tracker
    lose it.
  - Two runs drift in nearly orthogonal directions.
  - The heading inputs were amplified 100× by a normalisation clamp.
- **Night 14 November (`docs/gpu-night-plan-20261114.md`):**
  - A new tracking-error reference input (reference minus the current pose),
    from scratch at ×300.
  - A training tripwire with rollback to the latest healthy save, stepping
    the reference rate down to a floor of ×30.
  - Saves every 5 minutes; native evaluation of the newest save only.
  - Queued GPU stages move themselves to the front of aira admission.
  - Checks: unit tests, three CPU dry runs, error-mode CPU runs, and a Codex
    (Sol) review. The review found two rollback bugs; both are fixed and
    tested.
- **Status:** the `hf-night-20261114` user unit is launched and waits for
  01:00. Session check-ins are at 01:13, 02:47, 04:41 and 07:53.


## 14 November 2026, 08:30 — tracking-error input night closed (Claude)

- **Night 14 November (results §16; `docs/gpu-night-plan-20261114.md`):**
  - The tracking-error reference input keeps the native teacher walk intact
    on every evaluated save (0.037–0.040 m).
  - Development tracking plateaued from save 44 onwards: 0.592–0.596 mean
    fraction up to save 199, and 0.567 at save 325. That is no better than
    the best absolute-input save (0.596).
  - No save meets the bar; none is adopted.
- **Tripwire flaw:** the tripwire tripped on start-up bias after each
  resume and used up all 8 rollbacks by 01:24. The GPU was idle until the
  05:03 relaunch.
  - Fix (b3d7e89): the trainer ignores the first 50 iterations after each
    start.
  - The relaunch then tripped twice more, at iterations 149 and 157. Its
    threshold of 15 % is too close to error mode's 7–9 % baseline.
- **Machine load** from other sessions halved training speed after 05:00.
- **Next candidates:** superseded by the 13:30 entry below. A higher base
  lr is not one of them.

## 14 November 2026, 19:35 — why the tracker learns nothing: review and ranked next steps (Claude)

A review checked the code and the night data, with five lenses and a critic
that re-measured the claims. Its scripts are in
`~/tmp/human-fly/claude/ideas-scratch/critic/`. Corrected findings are in
`docs/gpu-night-plan-20261114.md`, "Reading".

- **No real gain.**
  - The development gain is one bistable start; the training clip
    lost-or-fell rate is flat at 0.68–0.71.
  - The KL early stop binds after 2–3.5 actor steps per iteration. The
    logged KL is diluted by a divisor bug, and the steps are
    noise-dominated.
  - Off the walk, graph-bal2x latches into a saturated co-contraction
    pattern within about 10 ticks, and "lost" episodes are falls in
    progress.
- **Ranked candidates**, none built yet:
  1. Observation clamp ±3 (measured zero-training gain 4 → 6 of 21
     survivals; walk 0.047 m). It is gated on the disturbance matrix.
  2. Reference pathway after the encoder tanh, plus a zero-initialised
     excitation-space head; base frozen; noise in excitation space. It has
     a daytime Jacobian gate.
  3. Full-rollout gradient accumulation with a per-epoch KL check, and a
     fix for the KL logging.
  4. The teacher walk at about 20 % of training ticks (now 74–83 %).
  5. Tripwire: a 300-episode window, which removes all three false trips
     on replay and still catches 13 November at iteration 604; rollback
     eligibility tied to the threshold; no rate cut.
  6. Paired time-to-fall evaluation on a denser start grid; re-score every
     save by day.
  7. A split-half gradient-cosine probe.
  8. Night arms run one after another (compute.lock is exclusive) through
     a wrapper, with iteration caps.
  9. A start-state and command probe: every start uses walk_forward (1, 0).
  10. An on-manifold start curriculum.
- **Rejected:**
  - a higher base lr or σ: the KL already binds, and the controls are
    saturated;
  - inverse dynamics plus DAgger, and per-clip experts, for now: days of
    work;
  - goal-pursuit reformulation: the owner's call.
- **Proposed night 15 November:** awaiting the owner's choice.
  - By day: items 1, 3, 4, 5 and the item-2 gate.
  - At night: arm B (item 2) until about 04:15, then arm A (the existing
    pathway with the enablers only) until about 07:05. Both start fresh
    from graph-bal2x.
  - An arm passes if its equal-weight per-clip lost-or-fell rate falls by
    at least 0.06 against its own early iterations.

## 16 November 2026, 08:05 — night closed: exploration noise was the limit (Claude)

- **Timeline:** the 15 November night did not run (my 14 November review
  ended at 19:35 and the go arrived at 02:33). 16 November: code built and
  launched at 03:11; arm A (σ 0.05) stopped at 04:41; arms B-sigma and
  C-sigma-easy (σ 0.135) ran 04:47–07:29. Results §17;
  `docs/gpu-night-plan-20261116.md`.
- **Built (18e2c40):** full-rollout actor update with an adaptive KL region
  and the KL logging fix; walk start share; tripwire window 300; rollback
  options; `scripts/night_arms.sh`; `--obs-clamp`.
- **Rejected by the disturbance gate:** the ±3 and ±5 input clamps (back
  pushes 10 → 4 and 7 of 20 survivors).
- **Result:**
  - σ 0.05 learned nothing (loss 0.684 → 0.679).
  - σ 0.135 learned slowly and steadily (loss 0.677 → 0.663, reward 0.592 →
    0.605); save B 193 reaches dev mean fraction 0.614, 3/13 completions,
    error 0.1985 m and teacher walk 0.039 m. It misses the bar (0.62, 4/13)
    narrowly, and one of its gains is the bistable start; not adopted.
  - No trips or rollbacks in 478 iterations.
- **Not done:** B's last save was not evaluated until 07:57 (wrapper skips
  the evaluation wait before a following arm).
- **Next night candidates:** continue B from save 193 for the whole window;
  a larger σ arm (after a CPU check that calm and the walk hold); evaluate
  every arm's last save; a denser development start grid.

## 19 November 2026, 12:00 — PufferLib reviewed: not adopted, three ideas kept (Claude)

Read PufferLib 5.0's trainer, loss and sweep code against `scripts/gpu_tracker.py`
(`docs/pufferlib-comparison-20261119.md`). Not a dependency (C/CUDA environments; our simulator, graph policy and
tripwire would have to be rebuilt). Measured on arm B of 16 Nov: the rollout is 92% of an iteration (19.4 s of
21.1 s), so faster updates or async pipelining cannot help. Found that our `log_std` does not learn in practice
(std 0.1353 over all 193 iterations; Adam lr 1e-6), so σ is a fixed hyperparameter. Kept: a scheduled σ after
tonight's D/E/F result, one CPU test of Muon on the reference layer, and a Protein-style sweep only if a short
run predicts the dense-grid gain. No trainer change; the 20 Nov night is unaffected.

## 20 November 2026, 07:45 — night: wide exploration noise let the tracker keep improving (Claude)

Arms D/E/F (σ 0.135/0.25/0.35) from B 193, relaunched at 01:30 after a cleanup deleted `venv-cuda` (rebuilt;
`ops/keep-list.md`). σ 0.35 rose steadily to dense 0.723 (seed 0.683, zero tracker 0.633); its last save clears the
old-grid bar (0.708, 6/13, 0.186 m, teacher walk 0.035 m). σ 0.25 flat; D ran at half lr after a restart rule
halved it. Candidate, not adopted: the disturbance matrix needs a tracker adapter in `eval_student`.
Details: `docs/gpu-night-plan-20261120.md`, `docs/claude-results-20261109.md` §18.

## 20 November 2026, 15:00 — F 527 fails the back-push gate (Claude)

Tracker disturbance matrix (teacher walk, 20 cases per condition, same pulses): back-push survivors zero tracker
8/20, B 193 8/20, **F 527 1/20** (mean fraction 0.625, 0.607, 0.464); calm and lateral level, mixed 0/20 for all.
The σ 0.35 night's gain on motion clips therefore costs back-push robustness; not adoptable. The walk noise check
caps σ at 0.35 (0.4 and above lose the walk). Tonight's G/H arms continue; each candidate save needs the matrix.
`docs/gpu-night-plan-20261121.md`.

## 21 November 2026, 08:00 — night: no plateau at sigma 0.35 (Claude)

Arm G, iterations 528–1037 from F 527: dense dev 0.723 → 0.798, old grid 0.772, 7/13, 0.175 m, teacher walk 0.041 m;
clean (no trips, no rejected steps). Arm H (walk share 0.07) stopped at ~684: my `RuntimeMaxSec=72000` was counted
from the 09:47 launch and killed the unit at 05:47 (1 h 43 min of GPU window lost). Pending on CPU: G 1037
disturbance matrix (F 527 had failed the back push, 1/20 against 8/20), H 681 evaluation. See
`docs/gpu-night-plan-20261121.md`, `docs/claude-results-20261109.md` §19.

## 21 November 2026, 13:15 — G 1037 fails the back-push gate (Claude)

Tracker disturbance matrix: back-push survivors graph-bal2x 8/20, B 193 8/20, F 527 1/20, **G 1037 0/20**; lateral
12/13/12/14, calm 20/20 for all. Back-push robustness falls as the motion score rises, so G 1037 is not adoptable.
H 681 equals G 683 (dense 0.744/0.743): walk share 0.07 had no effect. Next: force pulses in the tracker's training
episodes. `docs/gpu-night-plan-20261121.md`.

## 22 November 2026, 08:00 — back-push training: motion kept, back push partly recovered (Claude)

Arms I/J (25%/50% review-strength back pushes, from G 1037, ~195 iterations each): clean, dense dev 0.807/0.817
(G 0.798), old grid 0.780/0.781. Back-push survivors: I 1233 3/20, J 1232 0/20 (G 1037 0/20, graph-bal2x 8/20): more push exposure did not help; J 1232 dense 0.796.
No controller fell in any back-push run: the proxy counts loss of the reference (error above 0.4 m), not balance.
Also corrected my 21 Nov claim that the training episodes had no pushes (they had weak ones, 9–42 N).
`docs/gpu-night-plan-20261122.md`, `docs/claude-results-20261109.md` §20.

## 24 November 2026, 13:30 — back-push gate re-checked to the end of the walk (Claude)

`eval_tracker --keep-going` (no stop at reference loss). Correction: the tracker does fall under a back push (G 1037 20/20,
I 1233 17/20, J 1232 20/20 against graph-bal2x 12/20); my "no physical falls" reading came from stopping at the first loss.
Lateral is slightly better than graph-bal2x (6–7 against 8 falls). Diagnostic runs with the reference features scaled or
clamped are queued. `docs/claude-results-20261109.md` §21.

## 24 November 2026, 17:30 — the back-push falls come from the reference input; a velocity gate removes them (Claude)

With the reference ignored G 1037 falls as often as graph-bal2x (12/20); any weight on it adds falls (18, 20), and no single feature
group carries it. A gate that fades the reference when the reference-error velocity norm rises (0.6–1.0, latched 100 ticks)
gives held-out back falls 25/40 (graph-bal2x 27, ungated 36) at dense dev 0.785 (ungated 0.798). Paired 340-episode matrix running.
`docs/claude-results-20261109.md` §21.

## 24 November 2026, 19:30 — gated G 1037 passes the paired disturbance matrix (Claude)

G 1037 with the velocity gate B against graph-bal2x, 280 paired episodes: falls calm 0/0, wind 4 vs 5, lateral 38 vs 44, back 64 vs 62
(allowance 10). Meets the old-grid bar too (dense 0.785). Next: build the gate into the policy, then the 500-case review matrix.
Night 25 Nov arm K (continue G 1037) launched, waiting for 01:00. `docs/claude-results-20261109.md` §21.

## 25 November 2026, 08:00 — arm K: dense dev 0.856 (K 1485), gate keeps back pushes at graph-bal2x level (Claude)

Arm K (G 1037 continued, 544 iterations) ran clean: dense dev 0.798 → 0.856 at 1485, 0.842 at the last save 1581, then flat.
K 1581 with the velocity gate: dense 0.814, old grid 0.819 (8/13), back falls 11/20 and 24/40 held-out (graph-bal2x 12/20, 27/40).
Paired matrix of K 1581 running. `docs/gpu-night-plan-20261125.md`, `docs/claude-results-20261109.md` §22.

## 26 November 2026, 01:50 — K 1581 + gate passes the paired matrix; night 26 Nov trains with the gate in the loop (Claude)

K 1581 with the velocity gate, 280 paired episodes against graph-bal2x: falls calm 0/0, wind 6/5, lateral 27/44, back 59/62.
Trainer gained `--vel-gate` (reviewed, one blocker fixed). Unit `hf-night-20261126`: arm L (gate, until 04:50), arm M (gate +
25% back pushes, until 07:30), both from K 1581. `docs/gpu-night-plan-20261126.md`.


## 26 November 2026, 12:00 — night 26 Nov: the gate in the loop changes nothing measurable; three candidates pass the walk-proxy gate (Claude)

L (gate in the loop, 193 iterations) dense dev 0.822, M (gate + 25% back pushes, 178 iterations) 0.799, against gated K 1581 0.814
(noise ±0.015). Paired matrix against graph-bal2x (falls): calm 0/0/0, wind 5/5/7 of 40, lateral 44/27/28 of 100, back 62/62/57
of 100 (L, M). Old-grid bar met by both. Training under the gate did not win back the 0.03; back pushes did not help beyond noise.
Remaining before adoption: the review matrix's own source states, and the gate in any deployment path outside the two scripts.
`docs/gpu-night-plan-20261126.md`, `docs/claude-results-20261109.md` §23.

## 27 November 2026, 04:30 — the real review matrix agrees with the walk proxy; K 1581 + gate and L 1774 pass it (Claude)

New `scripts/eval_review_tracker.py` runs a tracker save on the 500-case review matrix with its real source states and the save's
gate (zero tracker reproduces graph-bal2x-full bit for bit). 100 cases per condition, physical falls against graph-bal2x: calm 0/0/0,
wind 31/27/33, lateral 39/27/26, back 58/62/61 (K 1581 gated, L 1774), mixed 100/100/100. Back within the allowance of 10.
Arm P (σ 0.25, 212 iterations) dense dev 0.797–0.819, no gain over L. Details `docs/gpu-night-plan-20261127.md`.

## 27 November 2026, 09:40 — lower sigma wins nothing; the review matrix rejects M 1759 on wind; L 1774 is the candidate (Claude)

Arms P (σ 0.25) and Q (σ 0.15) from L 1774: gated dense dev flat at 0.797–0.820 (L 0.802–0.823); at σ 0.15 the KL region binds (55 rejected
steps). Real review matrix, falls of 100 against graph-bal2x (wind/lateral/back): K 1581 + gate 27/27/62, L 1774 33/26/61, M 1759 56/24/58
(wind out: the 11 s proxy missed it), Q 2000 42/25/52 (wind at the edge). Candidate: L 1774, which meets every criterion on the real matrix.
Remaining: a control-loop consumer for tracker saves; wind check at the full horizon for any future candidate. `docs/gpu-night-plan-20261127.md`,
`docs/claude-results-20261109.md` §24.

## 27 November 2026, 19:30 — base-recovery tools built; confirmation sweep and the first base-PPO night queued (Claude)

Three tracks built and reviewed (b1e8ed4): the teacher sweep's axis bug is confirmed and fixed (legacy flag reproduces the old rows bit for bit); on forward velocity only k_time 0.05 helps, on back alone (21 against 16 of 30, p ≈ 0.13), so gate L is
undecided pending a fresh-pair confirmation (running); review matrix v2 declared (graph-bal2x selection falls of 20: calm 0, wind 8, lateral 5, back 8; noise floor 4 of 40 flips); the base PPO trainer has the T1 machinery and is queued for tonight
(`hf-night-20261128`, first GPU run, smoke gates it at 600 decisions/s). Daytime GPU held at stage 1 after the user reported mild lag. `docs/base-recovery-plan-20261127.md`, `docs/gpu-night-plan-20261128.md`.
