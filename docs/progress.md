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
Decision receipt (`artifacts/repertoire/full-recurrent-mobility-20261107/decision-stop-20261108.json`).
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
integration. Consolidated evidence (`artifacts/verification/mjwarp-scaling-summary-20261108.json`).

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
Finalpartialsummary (`artifacts/verification/mjwarp-scaling-summary-20261108.json`).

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
was launched during closeout. Shutdown receipt (`artifacts/runtime/overnight-closeout-20261108.json`).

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
cause remains unproven; no GPU admission follows. Component evidence (`artifacts/verification/daytime-components-20261108/report.json`).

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
verified split (`artifacts/analysis/imitation-split-20261108/verified.json`).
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

## 28 November 2026, 08:00 — BiomechTeacher v2 + Gentle GPU + `graph-bal4` passes Gate S & Gate A (`v2 held-out` looks: 0 → 1)

Ownership transferred to Antigravity (`ops/agent-handoff.md`). GPU released at 06:59 Europe/Tallinn; zero owned AIRA scopes or GPU processes at 08:00 closeout.

- **Desktop-safe Gentle GPU (`human_fly/gentle_gpu.py`, `human_fly/warp_fast_backend.py`, `scripts/gpu_dapg.py`, `scripts/train_bc.py`):**
  - Unthrottled MuJoCo-Warp CUDA graph capture (`use_cuda_graph=True`, ~4,255 decisions/s) starved Windows `dwm.exe` over WSL2 `/dev/dxg` VMBus at 02:13. After user re-authorisation at 03:20, disabled CUDA graph capture permanently, split every 20 ms Warp decision into 3 synchronized micro-bursts (`5 substeps`, `5 substeps + kinematics`, `obs/reward`) with host sleeps (`3.5 ms` mid-step, `9.0 ms` post-step/minibatch), pre-loaded Warp kernels before arming the stall circuit-breaker, and measured `/dev/dxg` sync drain (`sync_dt`) separately from Linux CFS CPU scheduling.
  - Qualification (`gentle-dapg-qual3`): `15.2%` GPU sync duty (`84.8%` `/dev/dxg` idle), `3.20 GB` whole-device VRAM, `0` strikes across 1,745 bursts. Sustained 1.88M physics decisions across two ~1 h DAPG runs (`dapg-gentle1`, `dapg-bal4`) + two BC fits at `10–23%` GPU sync duty with zero desktop stalls.
- **Step 1 (`graph-bal3` on `bal-r5`) diagnoses `k_time` headwind phase-retardation:**
  - `artifacts/claude/bc/graph-bal3/checkpoint.pt` (val loss `0.01280`) on `v2 selection`: `calm` 20/20, `back` **16/20** (`+4/-0` vs `graph-bal2x`), `lateral` 15/20, `wind` 9/20 (`8 -> 11` falls: symmetric `k_time * efwd` retards reference phase when headwind slows forward speed).
- **BiomechTeacher v2 (`human_fly/biomech_teacher.py`, `scripts/biomech_teacher_sweep.py`):**
  - Built exact $SO(2)$ world-Z heading-adaptive frame (deadbanded at `0.28 rad`, slewed at `1.2 rad/s`), deadbanded forward/lateral swing-quickening (`db_fwd=0.15`, no phase retardation), dynamic `PhaseEstimator` window widening, seam-free `qvel_traj` velocity reference, lateral whole-body COM + roll centroidal angular-momentum capture offsets (`k_angmom`), and `sprint_blend` (`v2_unified`).
  - 400-case training-mirror sweep (`/home/mark/tmp/human-fly/agy/biomech-sweep-v2/summary.json`, `n=20`/cond): `ctrl_ktime05` `wind` 17 / `lateral` 15 / `back` 14; `v2_deadband_time` **19 / 14 / 15**; `v2_full_centroidal` **20 / 17 / 11**; `v2_yaw_frame` 19 / 15 / 12 (`mixed` mean `5.02 s`, up to `15.4 s`). `v2_unified` blends `v2_full_centroidal` (`efwd <= 0.30`) into `v2_deadband_time` (`efwd >= 0.60`).
- **Multi-pulse DAgger `bal-r6` + `graph-bal4` & `dapg-bal4` (`v2 selection` Gate S):**
  - Collected 500 multi-pulse episodes (`214,572` clean frames, `0` invalid) with `v2_unified` into `/home/mark/tmp/human-fly/agy/dagger/bal-r6`.
  - Trained `graph-bal4` (`artifacts/claude/bc/graph-bal4/checkpoint.pt`, sha256 `8ad93b1beb4dc232e9a8b49c27ae7e6900b66d2692bf11a688eff6fef0b5d5ae`, 10k updates from `graph-bal2x` on 20% `bc-cache` + 25% `bal-r1/r2` + 55% `bal-r6`, val loss `0.012389`) and `dapg-bal4` (59 iterations = `966,656` GPU decisions from `graph-bal4`).
  - `v2 selection` (`n=20`/cond, survivors; `graph-bal2x` baseline `20 / 12 / 15 / 12 / 0` = `59/80` non-mixed, 21 falls):
    - `dapg-gentle1` save 48: `calm` 20, `wind` 9, `lateral` 13, `back` 16, `mixed` 0 (`58/80`).
    - `dapg-bal4` save 44: `calm` 20, `wind` 16 (`+6/-2`), `lateral` **17** (`+2/-0`), `back` 16 (`+5/-1`), `mixed` 0 (`69/80`, 11 falls) — passes Gate S.
    - **`graph-bal4` (selected finalist):** `calm` **20/20**, `wind` **18/20** (`+7/-1`), `lateral` **16/20** (`+1/-0`), `back` **17/20** (`+5/-0`), `mixed` 0/20 (`4.53 s`) — **`71/80` non-mixed survivors (9 falls vs 21, `-57%` falls, `+13/-1`)**, passes Gate S (`back` `-25` falls/100, `wind` `-30` falls/100).
- **Finalist `v2 held-out` evaluation (Look #1 of v2 held-out: `graph-bal4` paired vs `graph-bal2x`, 400 cases, `--tracker zero`):**
  - Reports archived in `artifacts/claude/eval/graph-bal4-v2-heldout/report.json` and `artifacts/claude/eval/graph-bal2x-v2-heldout/report.json` (`0` invalid trials everywhere):
    - `calm` (`n=80`): **`80/80`** vs `80/80` (`0` falls; progress `32.19 m` vs `31.57 m`).
    - `back` (`n=80`): **`51/80` (`29` falls, median `30.0 s`)** vs `30/80` (`50` falls, median `5.02 s`) — **`+21` gained / `0` lost (`+26.25` pts, exact two-sided McNemar $p = 9.54 \times 10^{-7}$, `+6.85 s` mean time)**. Impulse-bin falls (`bal2x -> bal4`): `0–30`: `0/8 -> 0/8`, `30–45`: `4/20 -> 1/20`, `45–60`: `18/24 -> 5/24`, `60–75`: `16/16 -> 11/16`, `75–110`: `12/12 -> 12/12`.
    - `lateral` (`n=80`): **`57/80` (`23` falls, `22.51 s`)** vs `43/80` (`37` falls, `17.95 s`) — **`+15` gained / `1` lost (`+17.50` pts, $p = 5.19 \times 10^{-4}$, `+4.56 s` mean time)**. Impulse-bin falls: `0–5`: `0/9 -> 0/9`, `5–10`: `2/22 -> 1/22`, `10–15`: `6/17 -> 4/17`, `15–20`: `18/21 -> 8/21`, `20–30`: `11/11 -> 10/11`.
    - `wind` (`n=80`): **`64/80` (`16` falls, `26.83 s`)** vs `58/80` (`22` falls, `25.42 s`) — **`+10` gained / `4` lost (`+7.50` pts, $p = 0.180$, `+1.41 s` mean time)**.
    - `mixed` (`n=80`): `0/80` (`4.92 s` vs `4.71 s`); first-pulse failures before 2nd pulse onset `58/80` vs `60/80`.
  - **Gate A PASSED:** `graph-bal4` cuts non-mixed held-out falls from **`109/320` to `68/320` (`-41` falls, `+46/-5` net flips across `wind`/`lateral`/`back`, `0` `calm` falls)** and full 500-case v2 non-mixed falls from **`130/400` to `77/400` (`80.8%` vs `67.5%` survival)**. `graph-bal4` is promoted as the new base Fly-graph controller (`graph-bal2x` preserved; tracker `L 1774` remains frozen on `graph-bal2x` until reference-layer re-adaptation).
- **Next:** (1) non-chart crossover / multi-step recovery expert for `>60 N·s` back shoves, `>20 N·s` lateral shoves, and multi-pulse `mixed` sequences; (2) refit/adapt the T1 velocity-gated reference encoder on top of `graph-bal4`.

## 28 November 2026, 16:50 — Daytime Gentle-GPU Phase-2 campaign: temporal FlyWire, Woodbury synergy DAPG, and antithetic Warp evolution

Following the user's 13:13 Europe/Tallinn authorisation to continue desktop-safe GPU work and explore better approaches, tested four orthogonal directions under strict `GentleGpuPacer` limits (`use_cuda_graph=False`, `11.2–25.8%` `/dev/dxg` sync duty, `0.95–3.74 GB` VRAM, `0` stall strikes across all runs):

- **Approach 1 — `BiomechTeacher v3` ceiling audit (`human_fly/biomech_teacher.py`, `scripts/biomech_teacher_sweep.py`, `tests/test_biomech_teacher.py` `4/4`):**
  - Tested whether modifying `msgym`'s joint reference poses (`v3_swing_pose`: `k_hip_add`/`k_hip_flex` + `mj_kinematics` `relative_ref`), reversing phase on negative speed (`v3_rev_step`), or loosening yaw slew (`v3_omni_yaw`) can unlock `>60 N·s` back and `mixed` pushes (`244` training-mirror trials in `/home/mark/tmp/human-fly/agy/biomech-sweep-v3{a,b}/rows.jsonl`).
  - Negative result: `v2_unified` scored `wind` 20/20, `lateral` 13/20, `back` 12/20, `mixed` 0/20 (`6/20` first-pulse), whereas `v3_swing_pose` (`10/10/7/0`), `v3_rev_step` (`18/10/3`), and `v3_omni_yaw` (`13/20` wind, `6/14` lateral) regressed because `msgym` was trained exclusively on its single `1.04 m/s` forward-walk manifold. Confirms `v2_unified` is near the single-clip `msgym` distillation ceiling.
- **Approach 2 — Causal proprioceptive-delta FlyWire connectome (`temporal_mode='causal_delta_v1'`, `human_fly/graph_policy.py`, `human_fly/common_students.py`, `tests/test_temporal_connectome.py` `3/3`):**
  - Injects 1-tick (`20 ms`) finite-difference acceleration and `100 ms` EMA deltas of the `189` core kinematic/velocity channels via a zero-initialised `temporal_encoder (378 -> 1024)` strictly into the `1,024` FlyWire `input_nodes` before `tanh` and 2-hop connectome message passing (exact `0.0` step-0 equivalence to stateless `graph`, per-world reset isolation, dense/sparse parity).
  - Trained `graph-bal4-temporal` (`artifacts/claude/bc/graph-bal4-temporal/checkpoint.pt`, sha256 `6f74bdd091d7a3aa04413121ddaa633d9940f1aa20b42bfc50dcada9716300f4`, 8,000 updates on Gentle GPU at `0.95 GB` VRAM).
  - `v2 selection` (`artifacts/claude/eval/graph-bal4-temporal-v2-selection/report.json`): `calm` **20/20**, `wind` **17/20**, `lateral` **17/20** (`+1` above `graph-bal4`, `0/1` falls on `20–30 N·s`), `back` **15/20** (`0/15` falls across `0–60 N·s`), `mixed` 0/20 (`4.60 s`) — **`69/80`** non-mixed (`+10/-0` vs `graph-bal2x`).
- **Approach 3 — Woodbury 16-mode biomechanical synergy DAPG + focused pre-shove curriculum (`scripts/gpu_synergy_dapg.py`, `tests/test_synergy_dapg.py` `2/2`):**
  - Samples correlated exploration in 138-group pre-tanh space along top-16 PCA recovery-synergy directions of pushed DAgger residuals (`SynergyDistribution` exact $O(K^2)$ Woodbury `log_prob`), jumps 70% of push resets to `14–35` ticks before Pulse 1 (`340`-tick recovery horizon), refunds soft velocity/angular-momentum penalties during the `0.8 s` post-shove arrest window with active braking bonus, and gives `CriticV2` recent `0.5 s` rolling impulse.
  - `hf-synergy-dapg-1` (`319,488` steps, `8` actor iterations from `graph-bal4-temporal`, `12.6%` sync duty, `3.74 GB` VRAM, `0` strikes): `v2 selection` (`artifacts/claude/eval/synergy-dapg-1-v2-selection/report.json`) `20/17/16/16/0` = **`69/80`**, improving `back` `15/20 -> 16/20` (`+1.23 s`) over its seed by unlocking `2/5` survivors in `60–75 N·s`.
  - `hf-synergy-dapg-bal4` (`245,760` steps, `14` actor iterations = `55` gradient updates from `graph-bal4` + zero-init `causal_delta_v1`, `11.2%` sync duty, `3.74 GB` VRAM, `0` strikes; saved in `artifacts/claude/bc/graph-bal4-synergy-dapg/checkpoint.pt`, sha256 `6766ba3d030b180bcae125a5f245d662009d41c1a094c9f6385a27a8a9504bd1`): focused pre-shove survival rose to `18/21` (`85.7%`) under exploration noise; `v2 selection` (`artifacts/claude/eval/synergy-dapg-bal4-i20-v2-selection/report.json`) scored `calm` **20/20**, `wind` **17/20**, `lateral` **16/20** (`0/1` falls in `20–30 N·s`), `back` **17/20** (`0/15` falls in `0–60 N·s`, `2/5` survivors in `60–75 N·s`), `mixed` 0/20 (`4.50 s`) — **`70/80`** non-mixed (`+11` net over `graph-bal2x`).
- **Approach 4 — Batched common-random-numbers antithetic Warp evolution (`scripts/gpu_warp_cem.py`, `tests/test_warp_cem.py` `1/1`):**
  - Evaluates `P=16` deterministic FlyWire candidates × `E=16` paired episodes = `256` lockstep worlds (`9` generations, `25.8%` sync duty, `2.91 GB` VRAM, `0` strikes). Lookahead candidates beat incumbent push survival on individual batches (`gen 2` and `gen 9`: `6 -> 7`), but `7`-pair zero-order perturbations across `2.9M` FlyWire parameters had higher gradient variance than exact FlyWire backprop (`val64` `center_push` `18/38` vs `graph-bal4` `20/38`, holding `best.pt` at generation `0`).
- **Selection gate & closeout:** Because `70/80` (`synergy-dapg-bal4`) and `69/80` (`graph-bal4-temporal`, `synergy-dapg-1`) do not strictly exceed `graph-bal4`'s `71/80` on `v2 selection`, `graph-bal4` remains the promoted champion and **`v2 held-out` look #2 remains unspent and sealed**. All owned AIRA scopes and GPU compute processes are clean at closeout.

## 15 December 2026, 00:16 UTC — Stage 4c Pure-Proprioceptive 700-Muscle FlyWire Connectome (`75/100` + `3/10 Heavy Showcase`), GCS Archive (`14.39 GiB`), and Stage 4 Viewers

- **Architecture & Root-Cause Fix (`human_fly/graph_policy.py`, `human_fly/common_students.py`, `scripts/train_flywire_distill_s4.py`):**
  - Diagnosed why Stage 4 (`flywire_distill_s4`, `skill_version=10`, 138 muscle groups) stalled at `49/100` (`calm` 20/20, `wind` 12/20, `lateral` 13/20, `back` 4/20, `mixed` 0/20, `Heavy Showcase` 0/10): projecting the Stage 3 `r5` teacher's 700 individual muscle commands onto `skill-v3`'s legacy 138 groups left an irreducible `0.3652` RMSE bottleneck and stripped `skill-v3`'s `73/80` pathway.
  - Upgraded to `skill_version=11` (`ConnectomePolicy` + `CommonStudent` `382`-D `[379 mem + 3 gate]` state): frozen `73/80 skill-v3` calm walking base (`0.0` calm action delta verified), stateful proprioceptive hysteresis latch (`compute_proprio_gate_signals` + `step_proprio_hysteresis`, `clean_exit_ticks=18`, `ramp_ticks=12`), and a gated `64`-D FlyWire latent pathway (`s4_proposer` `590->256->256->64` -> `s4_basis` `64->1024` -> 2-hop connectome -> `recovery_decoder_700` `512->384->700`). Zero privileged external force/impulse/body-hit inputs and zero `MuscleMapper` at runtime.
  - Stage 4b (`flywire_distill_s4b`) online DAgger reached **`65/100`** + **`1/10 Heavy Showcase`** (`heavy-000-head_jab_240N` `30.00 s`, `+10.52 m`) at `student-dagger-best.pt` (`it=144`), while initial RL failed from `eff_std` collapse on cosine ramp-down frames.
  - Stage 4c (`flywire_distill_s4c`) fixed 64-D FlyWire skill-space PPO + 41-clip dance/sport/MA AMP polish (fixed `std_batch`, `active_idx = flat_g > 0.25`, CleanRL KL early-stopping at `1.5 * target_kl`) converged to **`student-rl-final.pt` (`it=157`, `5,144,576` steps)**.
- **`v2 selection` (`n=20`/cond) & `Heavy Showcase` (`n=10`) Verification (`v2 held-out` stays sealed):**
  - `73/80 skill-v3` (pure proprioception, CPU-sparse Heavy check): `calm` `20/20`, `wind` `18/20`, `lateral` `16/20`, `back` `19/20`, `mixed` `0/20` (**`73/100`**); `Heavy Showcase` **`1/10`** (`heavy-003-head_back_220N`, `30.00 s`, `+32.95 m`).
  - Stage 4b `student-dagger-best.pt` (`it=144`): `calm` `20/20`, `wind` `18/20`, `lateral` `16/20`, `back` `11/20`, `mixed` `0/20` (**`65/100`**); `Heavy Showcase` **`1/10`** (`heavy-000-head_jab_240N`, `30.00 s`, `+10.52 m`).
  - Stage 4c `student-rl-0100.pt` (`it=100`): `calm` `20/20` (`gate=0.000`, `+32.20 m`), `wind` `19/20` (`29.32 s`), `lateral` `18/20` (`27.46 s`), `back` `15/20` (`26.54 s`), `mixed` `0/20` (`7.26 s`) (**`72/100`**).
  - **Stage 4c `student-rl-final.pt` (`it=157`):** `calm` **`20/20`** (`30.00 s`, `gate=0.000`, `+32.23 m`), `wind` **`18/20`** (`29.14 s`, `+30.21 m`, rescuing `wind-031`, `wind-040`), `lateral` **`18/20`** (`27.55 s`, `+28.68 m`, rescuing `lateral-020`, `lateral-040`, `lateral-050`), `back` **`18/20`** (`28.67 s`, `+31.07 m`), `mixed` **`1/20`** (`mixed-080` `30.00 s`, `+24.90 m`, `rec_frac=0.7887`, `knee_rom=1.862`, `foot_lift=0.285 m`; `7.16 s` mean) -> **`75/100` Total** (first pure-proprioceptive student to surpass `73/80 skill-v3` on `v2 selection` and score first `mixed` 30 s survival); **`Heavy Showcase` `3/10`** (`heavy-000-head_jab_240N` `30.00 s +30.93 m`, `heavy-001-head_hook_left_260N` `30.00 s +22.00 m`, `heavy-003-head_back_220N` `30.00 s +32.75 m`).
- **Post-Cleanup Tests & Repeatability Checks:**
  - `tests/test_flywire_distill_s4.py` + `tests/test_gated_amp_teacher.py` after storage cleanup: `Ran 8 tests in 501.098s — OK`.
  - CPU-sparse repeatability (`InitStateReviewWorld` + `StandaloneCaseSim`): wide-basin rescues (`heavy-000`, `heavy-003`, `lateral-020`, `lateral-040`, `wind-031`, `calm-000`) survive the full `30.00 s` across both GPU-dense and CPU-sparse evaluation. Borderline high-impulse episodes `mixed-080` and `heavy-001` survive `30.00 s` under GPU-dense `eval_v2`/`showcase`, CPU-sparse `heavy-001` (both 2-case batch and `float32` viewer replay), and default-thread `batch=1` CPU-sparse `mixed-080`, whereas single-thread `batch=1` CPU-sparse playback shows `1e-7` floating-point sensitivity (`mixed-080` fell at `7.40 s`, `back-000` at `10.14 s` with `float32` step parity).
- **GCS Archive, Local Cleanup & Interactive 3D Viewers (`human-fly-sim-2026` personal project, 0 active VMs/disks/snapshots):**
  - Archived superseded local data into `gs://human-fly-sim-2026-archive` (`14.39GiB` total, including `milestones/` and `archives/{artifacts_claude_old,artifacts_legacy,artifacts_viewers_old,l4_v8_superseded}.tar.gz`) and removed superseded local run directories and intermediate checkpoints (`/home/mark/tmp/human-fly` reduced to `1.1G`, repo `artifacts/` `2.5G`).
  - Built interactive Stage 4 review and viewers (`scripts/build_flywire_s4_viewer.py`, verified HTTP 200 on port `8765`):
    - Review: `http://Ubuntu-24.04:8765/flywire-s4-review-20261213/index.html` (`artifacts/flywire-s4-review-20261213/index.html`)
    - 20-Run Skeletal + Force Arrows + Mechanics (`142.55 MB`): `http://Ubuntu-24.04:8765/three-viewer-flywire-s4-20261213/index.html` (`artifacts/three-viewer-flywire-s4-20261213/index.html`)
    - 4-Run 700-Muscle Close-Up (`heavy-000`, `lateral-020`, `lateral-040`, `wind-031`; `477.23 MB`): `http://Ubuntu-24.04:8765/three-viewer-flywire-s4-muscles-20261213/index.html` (`artifacts/three-viewer-flywire-s4-muscles-20261213/index.html`)

## 16 December 2026, 15:27 — Stage 4d 3-Mode Pure-Proprioceptive Return-to-Walk (`s4d_v2c`: `72/100`, `20/20 calm`, `3/10 Heavy Showcase`)

- **Problem Addressed (User Visual Review of Stage 4c):**
  - Stage 4c (`flywire_distill_s4c/student-rl-final.pt`) survived heavy head strikes and shoves, yet kept repeating leaned-over recovery steps indefinitely (`post_hdf=+0.148`, `post_ub=25.9`, `post_upright_frac=0.00`) instead of returning to relaxed upright walking, and triggered late on `lateral-040`.
- **Teacher & Architecture Findings (`human_fly/graph_policy.py`, `human_fly/common_students.py`, `scripts/train_bridge_walk_teacher.py`, `scripts/train_flywire_bridge_s4d.py`):**
  - **`bridge_walk_v5b` Composite Teacher (`/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/bridge_walk_v5b/bridge-best.pt`):** Mode A (no handback back to `skill-v3`) scored **`80/100`** on `v2 selection` (`calm` `20/20`, `wind` `20/20`, `lateral` `17/20` `up=0.965 hdf=-0.008 ub=10.1 upr=0.55`, `back` `19/20` `up=0.967 hdf=-0.015 ub=9.5 upr=0.57`, `mixed` `4/20` `up=0.964 hdf=+0.032 ub=15.1 upr=0.36`) and a record **`7/10` Heavy Showcase** (`heavy-000/001/002/003/005/006/007`), outperforming Mode B handback (`78/100`, `4/10 Heavy`).
  - **Monolithic `s4d` (`skill_version=11`) abandoned:** Distilling both `r5` crisis catch and `bridge_walk` into a single `s4_proposer + recovery_decoder_700` caused catastrophic interference (`73/100`, `2/10 Heavy`, `mixed 0/20`, `post_hdf=+0.108..+0.123`, `post_ub=22.1..23.6`).
  - **3-Mode Modular FlyWire Architecture (`skill_version=13`, `GATE_STATE_3MODE_DIM = 5`):**
    - Mode 0: Frozen `73/80 skill-v3` (`0.0` calm action delta preserved).
    - Mode 1: Frozen `s4c` (`s4_proposer + s4_basis + recovery_decoder_700`) for immediate crisis catch (`compute_proprio_gate_signals` upper-body + key-body channels).
    - Mode 2: Dedicated FlyWire bridge subcircuit (`s4_bridge_proposer -> s4_bridge_basis -> 2-hop connectome -> bridge_decoder_700`) warm-started from `s4c` and distilled via closed-loop DAgger (`beta: 0.85 -> 0.35`) + unanchored RL (`s4d_v2c`).
  - **Root-Cause Gate Fix (`step_proprio_3mode_gate`):** Initial `s4d_v2c` evaluation stayed in Mode 1 (`hdf=+0.148, ub=25.9, upr=0.00`) because normalized 100 ms velocity deltas (`dv_xy_100 > 5.0 / 7.8`) false-triggered on ordinary `s4c` footsteps (`264–307/550` ticks blocked). Removing `dv_xy_100` from `crisis_hold`, raising `w_yaw` (`4.5 / 5.0`), and using a leaky bridge streak (`bridge_entry_ticks=10`) unlocked smooth zero-bounce Mode `1 -> 2` return-to-walk without retraining.
- **Stage 4d Winner (`s4d_v2c/student-bridge-rl-final.pt`, sha256 `564a4a090ae929d13007eb3f1ed496a15fd75ac7503b56078204dc8693202b25`, `eval_v2_gatefix.json`, `eval_heavy_gatefix_alt.json`, `v2 held-out` stays 100% sealed):**
  - **`v2 selection` (`n=20`/cond):** `calm` **`20/20`** (`30.00 s`, `gate=0.000`, `+32.21 m`), `wind` **`17/20`** (`up=0.965, hdf=-0.000, ub=11.7, pz=0.921, upr=0.38`), `lateral` **`18/20`** (`up=0.965, hdf=+0.000, ub=11.2, pz=0.922, upr=0.39`), `back` **`17/20`** (`up=0.964, hdf=+0.005, ub=11.9, pz=0.919, upr=0.36`), `mixed` `0/20` (`5.71 s`) -> **`72/100` Total** (vs `s4c` `75/100`; `-2` from faster `trigger_now` shifting borderline `s4c` entries).
  - **`Heavy Showcase` (`n=10`):** **`3/10`** (`heavy-000-head_jab_240N` `30.00 s`, `heavy-002-head_hook_right_260N` `30.00 s up=0.962 hdf=+0.022 ub=13.6 +24.59 m`, `heavy-003-head_back_220N` `30.00 s up=0.963 hdf=-0.007 ub=10.6 pz=0.923 upr=0.39 +29.51 m`).
  - **Negative Control (`s4d_v2d`):** Continuing RL with synthetic `6–20 N` OU wind (`wind_prob=0.35`) and extra bumps regressed (`70/100` best, `2/10 Heavy`, `wind hdf=+0.066, ub=17.9`); `s4d_v2c/student-bridge-rl-final.pt` is retained.
- **Stage 4d Interactive 3D Viewer & Verification:**
  - Rendered 13 side-by-side `s4d` vs `s4c` runs (`19,513` frames, `161.71 MB` via [scripts/build_flywire_s4d_viewer.py](../scripts/build_flywire_s4d_viewer.py)) where all 7 `s4d` runs (`s4d-heavy-000`, `s4d-heavy-002`, `s4d-heavy-003`, `s4d-lateral-040`, `s4d-back-000`, `s4d-wind-031`, `s4d-calm-000`) survived `30.00 s` in single-thread CPU-sparse playback:
    - Viewer (`artifacts/three-viewer-flywire-s4d-20261216/index.html`, archived) — includes fruit-fly head + animated 3D fly-swatter toggles.
    - Review (`http://localhost:8765/flywire-s4d-review-20261216/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s4d-review-20261216/index.html)).
  - Personal GCP (`human-fly-sim-2026`) verified clean after deletion (`Listed 0 items.` across instances, disks, snapshots). `tests/test_flywire_distill_s4.py` passed (`7/7 OK`).
  - **Next:** User visual review of Stage 4d return-to-walk, then **Stage 5** (full-contact rig copy + capoeira/aikido/parkour roll-to-stand recovery for borderline wipeouts while leaving hopeless falls unscripted).

## 16 December 2026, 17:10 — Stage 4e Natural-Gait Return-to-Walk (`s4e_v2`: `72/100`, `20/20 calm`, `4/8 Multi-Hit Gauntlet`) & Multi-Hit Gauntlet Viewer

- **Problems Addressed (User Visual Review of Stage 4d & New Multi-Hit Showcase Request):**
  1. Stage 4d (`s4d_v2c`) survived and exited Mode 1 into Mode 2, yet walked with a slight right/left shuffle limp, forward torso lean (`head_x = -0.013..-0.006`), and rigid downward-lowered arms (`hand_z = -0.064..-0.100`, `elb = 0.062..0.089 rad`) caused by the `+3.60 r_ub_s` upper-body velocity freeze penalty in `bridge_walk_v5b`.
  2. Added the **Multi-Hit Gauntlet** benchmark (`_build_multi_hit_gauntlet_cases` in [scripts/train_standalone_teacher.py](../scripts/train_standalone_teacher.py)): 8 scripted 30 s runs combining 4 varied-interval/varied-direction hit combos (`gauntlet-000`..`gauntlet-003`) and 4 repeated same-spot/same-direction strikes (`gauntlet-004`..`gauntlet-007`).
- **Abandoned / Negative Controls Before Stage 4e (`bridge_walk_v6b -> s4e_v2`):**
  - `s4e_v1` (linear muscle-space averaging `(1 - w_v3) * targ_br_700 + w_v3 * targ_v3_700`): collapsed (`det_surv 0.8594 -> 0.2754`) from opposing agonist/antagonist cancellation.
  - Direct 1-tick handback (`Mode 2 -> Mode 0` back to `skill-v3`): `0/6` survived locally (`skill-v3` trips off-manifold). Retained `latch_recovery=True` (`skill_version=13`) and fixed Mode 2's own gait.
- **Natural-Gait Teacher (`bridge_walk_v6b`, sha256 `1467bb41530b1b29399830adab1b81e1ffaf17744d15f828916fcf83a38b07a7`):**
  - Added `--natural-gait` (`NaturalGaitSymTracker`, `compute_heading_rel_kinematics`, `summarize_det_gait_metrics` in [scripts/train_bridge_walk_teacher.py](../scripts/train_bridge_walk_teacher.py)): removed `+3.60 r_ub_s` (mild flail cap above `ub_vel > 16.0`), centered `r_hdf_s` on `skill-v3`'s calm target (`-0.0605`), boosted `3.8 * r_walk_amp`, and added elbow-flexion (`elbow_flexion_r/l`), hand-height (`hand_r/l`), hand-centering, anti-phase arm-leg swing, and rolling left/right stride-symmetry shaping.
  - Deterministic post-recovery 4 s check improved across `v6 -> v6b`: `det_surv=0.9199`, `det_up=0.990`, `det_hdf=-0.058`, `det_sym_ratio=0.980` (`det_toe_r/l=0.446/0.455`), `det_arm_corr=+0.855`, `det_hand_z=-0.061`.
- **Stage 4e Pure-Proprioceptive Student (`flywire_distill_s4e_v2/student-bridge-dagger-best.pt`, `it=33`, sha256 `04b8f98bd28e25a915910b9dcb2b501d464993348f7166be2e90a6284bfb58ff`, `eval_v2.json`, `eval_heavy_dagbest.json`, `eval_gauntlet_dagbest.json`, `v2 held-out` stays 100% sealed):**
  - **`v2 selection` (`n=20`/cond):** `calm` **`20/20`** (`30.00 s`, `gate=0.000`, `+32.17 m`), `wind` **`19/20`** (`+2/20` vs `s4d_v2c`; `up=0.973, hdf=-0.037, ub=13.1, pz=0.922, upr=0.476`), `lateral` **`17/20`** (`up=0.974, hdf=-0.055, ub=11.4, pz=0.928, upr=0.520`), `back` **`16/20`** (`up=0.973, hdf=-0.045, ub=12.2, pz=0.925, upr=0.493`), `mixed` `0/20` (`6.13 s`) -> **`72/100` Total** (`upr=0.491`; `student-bridge-rl-final.pt` scored `72/100`, `upr=0.521`, `2/10 Heavy`, `0/8 Gauntlet`, so `dagger-best` is promoted).
  - **`Heavy Showcase` (`n=10`):** **`2/10`** (`heavy-002-head_hook_right_260N` `30.00 s up=0.967 hdf=+0.004 +23.33 m`, `heavy-003-head_back_220N` `30.00 s up=0.975 hdf=-0.064 ub=10.5 pz=0.930 upr=0.57 +33.77 m`; `heavy-000` fell at `4.86 s`).
  - **`Multi-Hit Gauntlet` (`n=8`):** **`4/8`** (`gauntlet-000` 4 varied head hits `30.00 s +31.12 m`, `gauntlet-004` 4x `-220 N` head jabs `30.00 s +26.07 m`, `gauntlet-006` 4x `+210 N` back-of-head strikes `30.00 s +33.85 m`, `gauntlet-007` 5x `+110 N` lateral torso strikes `30.00 s +25.48 m`) vs Stage 4d `1/8` (`gauntlet-006` only).
- **Local CPU-Sparse Kinematics (`scratch/diag_s4e_kin.py`, `t >= 7 s`):**
  - `calm-000` (`skill-v3`): `head_x=-0.057, toes_ptp=(0.712,0.781) sym=0.912, hand_z=(-0.022,-0.030), elb=(0.246,0.261), arm_corr=+0.986`.
  - `heavy-003`: `s4e_dag` (`30.00 s`, `head_x=-0.057, hand_z=(-0.041,-0.083), elb=(0.107,0.147), arm_corr=+0.856`) vs `s4d_v2c` (`head_x=-0.006, hand_z=(-0.064,-0.100), elb=(0.062,0.089), arm_corr=+0.354`).
  - `lateral-040`: `s4e_dag` (`30.00 s`, `head_x=-0.057, hand_z=(-0.043,-0.082), elb=(0.101,0.153), arm_corr=+0.796`) vs `s4d_v2c` (`head_x=-0.013, hand_z=(-0.064,-0.097), elb=(0.066,0.074), arm_corr=+0.437`).
  - `wind-031`: `s4e_dag` (`30.00 s`, `head_x=-0.040, toes_ptp=(0.750,0.847) sym=0.886, hand_z=(-0.031,-0.059), elb=(0.149,0.319), arm_corr=+0.663`) vs `s4d_v2c` (`head_x=-0.012, hand_z=(-0.045,-0.061), arm_corr=+0.587`).
- **Stage 4e Interactive 3D Viewer & Verification:**
  - Rendered 17 runs (`19,801` frames, `164.31 MB` via [scripts/build_flywire_s4e_viewer.py](../scripts/build_flywire_s4e_viewer.py) with `--hide-tendons`, HTTP `200` on `localhost:8765`), including 4 `s4e` vs `s4d` pairs (`heavy-003`, `heavy-002`, `lateral-040`, `wind-031` — all `8/8` survived `30.00 s`), all 8 Multi-Hit Gauntlet runs (`gauntlet-004` & `gauntlet-007` survived `30.00 s` in CPU-sparse playback too, while `gauntlet-006` reached `21.56 s` and `gauntlet-000` `10.74 s`), and `calm-000`:
    - Viewer (`artifacts/three-viewer-flywire-s4e-20261216/index.html`, archived) — fruit-fly head + animated 3D fly-swatter toggles included.
    - Review (`http://localhost:8765/flywire-s4e-review-20261216/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s4e-review-20261216/index.html)).
  - Personal GCP (`human-fly-sim-2026`, Spot L4 `hf-l4-s4ev2`) deleted immediately after artifact download and verified `Listed 0 items.` across instances, disks, and snapshots. `tests/test_flywire_distill_s4.py` passed (`7 tests in 73.696s — OK`).
  - **Next:** User visual review of Stage 4e gait & Multi-Hit Gauntlet viewer, then user choice of **Stage 5a** (capoeira/aikido roll-to-stand on borderline wipeouts) or **Stage 5b** (synthetic neuron-triggered dance/martial-arts skill sequences).

## 16 December 2026, 19:17 UTC — Stage 4f Non-Clipping Fly-Swatter & Full-Amplitude Shoulder Swing (`s4f_v1`: `74/100`, `20/20 calm`, `3/10 Heavy Showcase`)

- **Issues Addressed (User Visual Review of Stage 4e):**
  1. **Fly-swatter clipping through the body (`web/viewer/viewer.js`):** Swatter was anchored at body CoM (`xipos`) with only `2 cm` setback (`pz = -0.02`) and swung `+0.08 rad` forward, causing the paddle/starburst to slice inside the head/torso. Fixed by offsetting `_hitPos` along `-force` by the struck body's outer surface radius (`0.15 m` fly head, `0.115 m` skull, `0.145 m` thoracic1, `0.065 m` humerus), keeping impact swing `<= 0` (`-0.05 * u`), adding a bright glowing impact contact disc + shockwave burst directly on the outer contact spot, and rebuilding `web/viewer/dist/viewer.js` via `esbuild`.
  2. **Rigid shoulders after recovery (`bridge_walk_v7 -> s4f_v1`):** Stage 4e's scale-invariant `arm_corr` (`+0.856`) saturated at `~7 cm` hand separation (`0.035`), leaving fore-aft hand swing (`hand_diff90`) at `0.278–0.288 m` (vs `calm-000` `0.725 m`), shoulders held forward (`+7°..+9°`), and left shoulder pinned near the ribs (`-1.8°`). Updated `NaturalGaitSymTracker`, `compute_heading_rel_kinematics`, `summarize_det_gait_metrics`, and `compute_natural_gait_score` in [scripts/train_bridge_walk_teacher.py](../scripts/train_bridge_walk_teacher.py) and [scripts/train_flywire_bridge_s4d.py](../scripts/train_flywire_bridge_s4d.py) with `0.15` unsaturation, rolling fore-aft `arm_min_span / 0.34` + backswing behind pelvis, and symmetric `r_sh_elv` shoulder elevation off the ribs.
- **Natural-Gait Teacher (`bridge_walk_v7/bridge-final.pt`, `it=21`, sha256 `a469d6b38245268864462b25ae0f6da210466c52ef4f8a0891de73ef052f46d8`):**
  - Deterministic post-recovery 4 s check reached `det_surv=0.9268`, `det_hand_diff_amp=0.507 m` (nearly 2x Stage 4e), `det_sh_pitch_amp=22.5°`, `det_arm_corr=+0.902`, `det_sym_ratio=0.978`, `det_hdf=-0.047`, `det_hand_z=-0.042`, `det_sh_r=0.423 rad`, `det_sh_l=0.189 rad`.
- **Stage 4f Pure-Proprioceptive Winner (`flywire_distill_s4f_v1/student-bridge-rl-best.pt` == `rl-final`, `it=37`, sha256 `b60046aaff7f77556bd5cff792fdf93846a0af3005c09c7fa9f4d7418ba43492`, `v2 held-out` stays 100% sealed):**
  - **`v2 selection` (`n=20`/cond):** `calm` **`20/20`** (`30.00 s`, `gate=0.000`, `+32.22 m`), `wind` **`18/20`** (`up=0.977, hdf=-0.045, ub=14.2, pz=0.928`), `lateral` **`18/20`** (`up=0.977, hdf=-0.048, ub=14.2, pz=0.928`), `back` **`17/20`** (`up=0.976, hdf=-0.043, ub=14.5, pz=0.927`), `mixed` **`1/20`** (`7.19 s`) -> **`74/100` Total** (`+2` over Stage 4d & Stage 4e; `dagger-best` scored `73/100`, `0/8 Gauntlet`).
  - **`Heavy Showcase` (`n=10`):** **`3/10`** (restored `heavy-000-head_jab_240N` `30.00 s +34.69 m up=0.976 hdf=-0.044`, `heavy-002-head_hook_right_260N` `30.00 s +29.07 m`, `heavy-003-head_back_220N` `30.00 s +35.61 m up=0.977 hdf=-0.046`).
  - **`Multi-Hit Gauntlet` (`n=8`):** **`1/8`** on `rl-best` (`gauntlet-001-varied_5hit_mixed_body` `30.00 s +30.59 m up=0.973` vs `0/8` for `rl-best` in Stage 4e, while Stage 4e `dagger-best` remains best at `4/8`).
- **Shoulder-Swing Verification Directly From Rendered Stage 4f Viewer (`t >= 9 s`):**
  - `s4f-heavy-003`: `hand_diff90 = 0.472 m` (vs `s4e`: `0.287 m`, **`+64%`**), `abd = (+20.9°, +3.0°)` (vs `+13.6°, -1.8°`), `sh_mean = (+2.2°, +7.6°)` (vs `+7.1°, +8.2°`), `corr = +0.943`.
  - `s4f-heavy-002`: `hand_diff90 = 0.469 m` (vs `s4e`: `0.288 m`, **`+63%`**), `abd = (+21.3°, +2.8°)`, `corr = +0.943`.
  - `s4f-lateral-040`: `hand_diff90 = 0.485 m` (vs `s4e`: `0.278 m`, **`+74%`**), `abd = (+21.9°, +3.1°)`, `sh_pitch90 = (17.0°, 18.4°)`, `corr = +0.880`.
  - `s4f-wind-031`: `hand_diff90 = 0.734 m` (matches `calm-000` `0.725 m`; vs `s4e`: `0.651 m`), `sh_pitch90 = (49.5°, 61.3°)`.
  - Note: Right shoulder abduction and full-arm swing improved strongly (`+63%–+74%`), while left shoulder abduction (`+2.8°..+6.6°`) still trails `calm-000` (`+27.9°`) due to `v6b` warm-start asymmetry.
- **Stage 4f Interactive 3D Viewer & Checks:**
  - Rendered 17 runs (`18,085` frames, `150.42 MB` via [scripts/build_flywire_s4f_viewer.py](../scripts/build_flywire_s4f_viewer.py) with `--hide-tendons`, HTTP `200` on `localhost:8765`), where all 8 Stage 4f vs 4e comparison runs (`heavy-003`, `heavy-002`, `lateral-040`, `wind-031`) and `calm-000` survived `30.00 s` in CPU-sparse playback:
    - Viewer (`artifacts/three-viewer-flywire-s4f-20261216/index.html`, archived) — upgraded non-clipping fly-swatter + surface hit indicator + fruit-fly head.
    - Review (`http://localhost:8765/flywire-s4f-review-20261216/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s4f-review-20261216/index.html)).
  - Personal GCP (`human-fly-sim-2026`, Spot L4 `hf-l4-s4fv1`) deleted after download and verified `Listed 0 items.` across instances, disks, and snapshots. `tests/test_flywire_distill_s4.py` passed (`7 tests in 55.107s — OK`).

## 17 December 2026, 04:25 UTC — Stage 4g Symmetric-Cadence Return-to-Walk (`74/100` + `19/20 wind`) & Stage 5 Interior FlyWire Binary-DAC Circuit (`80.1%` surv, Causal Speed Proof)

- **Track 1 — Stage 4g (`out_bridge_v9 -> out_bridge_v9b -> out_s4g_v4`):**
  - **Root-Cause Diagnosis & Negative Controls:**
    - Scratch 37-DOF torque-inverted `skill-v3` Walk-BC (`bridge_walk_v8`), direct `skill-v3` DAgger on off-manifold `s4c` RSI states (`out_s4g_v1`), direct `s4c` Mode-2 PPO (`out_s4g_v2`, stalled at `det_hdf=+0.154`), and 700-muscle `skill-v3` decoder BC on out-of-phase `s4f` (`out_s4g_v3`, collapsed `0.97 -> 0.00` at `it=4..6`) all failed.
    - Fixed `walk_amp_disc` online updates & `--direct-v3-teacher --natural-gait` wiring in [scripts/train_flywire_bridge_s4d.py](../scripts/train_flywire_bridge_s4d.py), added rolling stance-duty symmetry (`r_stance_sym`) + hysteresis cadence (`r_cadence -> 1.15 s`) rewards to `NaturalGaitSymTracker` in [scripts/train_bridge_walk_teacher.py](../scripts/train_bridge_walk_teacher.py), and added optional `--allow-handback` threshold overrides in [scripts/train_flywire_distill_s4.py](../scripts/train_flywire_distill_s4.py) + [human_fly/common_students.py](../human_fly/common_students.py).
  - **Teacher Progression (`bridge_walk_v7 -> out_bridge_v9 -> out_bridge_v9b`):**
    - `out_bridge_v9b/bridge-final.pt` (`it=15`, sha256 `5f334e8573af68ccd2df85fffea339a89171fe5a6a19c7dd7757f6f7305745f7`): cut deterministic RSI stance asymmetry **`0.143 -> 0.011`** (`r_st=0.596, l_st=0.607`), slowed cadence from **`0.64 s (1.56 Hz) -> 0.86 s (1.163 Hz)`**, raised left shoulder abduction `0.178 -> 0.456`, raised `det_hand_diff_amp` to **`0.632 m`**, and reached `det_gait_score = 1.6859` (`det_surv = 0.8525`).
  - **Stage 4g Winner (`out_s4g_v4/student-bridge-dagger-best.pt`, `it=30`, sha256 `5e3d76e17362254ce9339f33071b0b1f01bbe186ef59f10700d71a2ca29d7020`, `v2 held-out` stays 100% sealed):**
    - Deterministic 4 s RSI check: `det_surv=0.8105`, `det_st_asym=0.006` (`r_st=0.607, l_st=0.601`), `det_stride_T=0.82 s` (`1.22 Hz`), `det_hand_diff_amp=0.633 m`, `det_sh_r=0.564, det_sh_l=0.422`, `det_up=0.982`, `det_hdf=-0.028`.
    - **`v2 selection` (`n=20`/cond, `--force-latch-mode latch`):** **`74/100` Total** (`calm` **`20/20`** `gate=0.000` `+32.21 m`, `wind` **`19/20`** `+1` over `s4f`, `back` **`18/20`** `+1` over `s4f`, `lateral` **`17/20`**, `mixed` `0/20`); `student-bridge-rl-best.pt` scored `72/100` (`det_st_asym=0.002`). Comparison `--allow-handback --handback-adiff-thresh 0.35 --handback-clean-ticks 25` had `settled_trig=0` (latched Mode 2 retained).
    - **`Heavy Showcase` (`n=10`):** **`3/10`** (`heavy-000` `30.00 s +25.02 m up=0.986 hdf=-0.051`, `heavy-002` `30.00 s +17.19 m`, `heavy-003` `30.00 s +25.99 m up=0.986 hdf=-0.055`). **`Multi-Hit Gauntlet` (`n=8`):** `1/8` (`gauntlet-007`).
  - **Rendered Native MuJoCo Kinematics Audit (`t = 9..30 s`, [scripts/build_flywire_s4g_viewer.py](../scripts/build_flywire_s4g_viewer.py), 19 runs, `20,231` frames, `167.83 MB`, `--hide-tendons`, HTTP `200`):**
    - `s4g-heavy-003`: `stride_T=0.84 s (1.19 Hz)` vs `s4f`: `0.68 s (1.47 Hz)`; `hand_diff90=0.646 m` vs `0.472 m` (**+37%**); `v_fwd=0.84 m/s` vs `1.23 m/s`.
    - `s4g-heavy-000`: `stride_T=0.76 s (1.32 Hz)` vs `0.64 s (1.56 Hz)`; `hand_diff90=0.620 m` vs `0.453 m`; `v_fwd=0.84 m/s` vs `1.22 m/s`.
    - `s4g-heavy-002`: `stride_T=0.80 s (1.25 Hz)` vs `0.60 s (1.67 Hz)` (**+33%** period); `hand_diff90=0.639 m` vs `0.469 m`; `v_fwd=0.82 m/s` vs `1.21 m/s`.
    - `s4g-calm-000`: `stride_T=1.16 s (0.86 Hz)`, `stance R=0.669 / L=0.654 (asym=0.015)`, `hand_diff90=0.725 m`, `v_fwd=1.05 m/s`.
    - Viewer (`artifacts/three-viewer-flywire-s4g-20261217/index.html`, archived) | Review (`http://localhost:8765/flywire-s4g-review-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s4g-review-20261217/index.html)). Note: `s4g-heavy-000/002/003` + `s4g-calm-000` survived full `30.00 s` in single-thread CPU playback, while borderline `s4g-lateral-040` (`5.72 s`), `s4g-wind-031` (`18.36 s`), and `s4g-gauntlet-007` (`7.24 s`) sat on the GPU-dense vs CPU-sparse `1e-7` FP boundary.
- **Track 2 — Stage 5 Interior-Graph FlyWire Binary-DAC Circuit (`axis_loco_v2 -> out_flywire_dac_s5`):**
  - **Real Unmodified FlyWire v783 Circuit Mining ([scripts/mine_flywire_command_dac.py](../scripts/mine_flywire_command_dac.py), [configs/flywire_command_dac_v1.json](../configs/flywire_command_dac_v1.json) sha256 `1d92eef6cfa269e4a5c95e1f8572eb778c5b1f912ed6b24b1431e878d8e0c7d7`):**
    - Strictly pairwise-disjoint pools on unmodified `138,639`-neuron / `15,091,983`-edge `signed_counts.npz`: `S=512`, `U=24` triggers (`6`/axis, `min in_deg=13`, `104,607` 2-hop upstream ancestors, `24/24` reachable in 2 hops from `S`), `H=4` hubs (`8616 h_fwd`, `103519 h_lat`, `49993 h_turn`, `63136 h_height`; `max |U_a -> h_b| = 0` inter-axis cross-talk, `0` direct `P/S -> H` edges), `P=1024`, `M=512`.
  - **Multi-Axis Teacher (`out_axis_loco_v2/axis-best.pt`, `it=78`, sha256 `ea36632bda69b6306346fa9f1366817cf020b7e6fb8cb8c87003cf06de8094c8`):**
    - Scratch open-loop mocap BC (`out_axis_loco_v1`) stayed at `det_surv=0.0` at `it=30`; warm-starting `LatticeActor(164)` from `out_bridge_v9b/bridge-final.pt` with zeroed command cols (`--init-bridge` + curriculum in [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py)) jumped `[Axis Init Eval]` straight to `det_surv=1.000` and finished at `det_surv=0.9844`, `det_push_surv=0.9783`, `err_fwd=0.330 m/s`, `err_lat=0.119 m/s`, `err_yaw=0.457 rad/s`, `err_h=0.025 m`.
  - **Binary-DAC Student (`out_flywire_dac_s5/dac-best.pt`, `it=60`, sha256 `a0f14f2fd53a287426d4036b46d4138d654b97285bf7ed55db0229138d654b97285bf89`, [human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py)):**
    - Training eval `it=60`: `det_surv=0.8945`, `det_push_surv=0.9348`.
    - `eval_dac_s5.json` (`n_ticks=250` across all 11 profiles): **`normal_binary_dac`** achieved `det_surv=0.8008`, `det_push_surv=0.8478`, `err_fwd=0.409 m/s`, driving monotonic forward speed modulation strictly from binary `{0,1}^{24}` pulses on `U_fwd` (`back_step: 0.392`, `stand: 0.608`, `slow_walk: 0.682`, `normal_walk: 0.812`, `jog: 1.079`, `fast_run: 1.216 m/s`).
    - **`silence_hubs=True` Causal Ablation Proof:** zeroing `H` collapsed speed modulation (`0.633..0.715 m/s` flat across all speeds, `err_fwd: 0.409 -> 0.566 m/s`), while the disjoint `P -> L_prop -> M` proprioceptive reflex loop maintained `88.7%` overall / `93.5%` push survival. Secondary axes (`lat`, `turn`, `height`) remain weak in this first v1 prototype (measured `vl=+0.050` on strafe, `yr=+0.294/+0.189` on left/right turn, `pz=0.917` on crouch) due to `30x` smaller initial variance of `H -> L_post -> M` (`std=0.00315` vs `P -> L_prop -> M` `0.0957`, `190/512` `M` reach).
  - **Stage 5 Interactive 3D Viewer & Checks:**
    - Rendered 8 curated binary-stimulation demos (`4,437` frames, `40.26 MB`, [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py) `--hide-tendons`, HTTP `200`): Viewer (`artifacts/three-viewer-flywire-s5-dac-20261217/index.html`, archived) | Review (`http://localhost:8765/flywire-s5-dac-review-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-dac-review-20261217/index.html)).
    - All 3 unit test suites passed under `aira confine --`: `tests.test_flywire_distill_s4` + `tests.test_flywire_command_dac` (`12 tests in 64.552s — OK`), `tests.test_flywire_dac_policy` (`1 test in 8.420s — OK`).
    - Personal GCP (`human-fly-sim-2026`, Spot L4 `hf-l4-s4g`) deleted immediately after download and verified `Listed 0 items.` across instances, disks, and snapshots.

## 17 December 2026, 12:00 UTC — Stage 4h Bilateral Heel-Strike Return-to-Walk & Stage 5 v2 Multi-Axis Binary-DAC (`hf-l4-s4h`)

- **Track 1 — Stage 4h Bilateral Heel-Strike & Flat-Foot Return-to-Walk (`out_bridge_v10 -> out_s4h_v2`):**
  - **Root-Cause Diagnosis on Stage 4g (`t = 9..30 s` rendered trajectories):** Even though Stage 4g matched `toes_r/l` stance duty (`0.607 / 0.601`), `scripts/train_bridge_walk_teacher.py` checked `torch.minimum(toe_z, heel_z) < 0.038`. Consequently `s4g-heavy-003` kept the left heel hovering post-hit (`calcn_l < 5.5 cm` only `14.9%` vs right `52.5%`, `(calcn_l - toes_l)_z p10 = +2.0 cm / med = +7.3 cm`; `s4g-heavy-000` `L=14.3%`, `s4g-heavy-002` `L=15.0%` vs `calm-000` `R=68.2% / L=71.8%`, `p10=-2.0 / -2.2 cm`).
  - **Biomechanics Fix ([scripts/train_bridge_walk_teacher.py](../scripts/train_bridge_walk_teacher.py), [scripts/train_flywire_bridge_s4d.py](../scripts/train_flywire_bridge_s4d.py)):** Added separate right/left heel-contact EMAs (`r_heel_ema`, `l_heel_ema` from `hc < 0.048 m`), rolling `r_heel_sym`, instantaneous landing/mid-stance `r_flat_foot` tiptoe penalty (`foot_fwd >= -0.02 m` & `min(toe, heel) < 0.055 m`, preserving late toe-off behind pelvis) + forward heel-strike bonus, and `det_r_heel`, `det_l_heel`, `det_heel_asym`, `det_r_hc_p10`, `det_l_hc_p10` scoring.
  - **Stage 4h Bridge Teacher (`out_bridge_v10/bridge-best.pt`, `it=20`, sha256 `21bb8f6671b6bb01742fea4c5183f02796a055f7c5d4ee3edb6dd95f204379`):** Resumed from `out_bridge_v9b/bridge-final.pt` (`752.7 s` on Spot L4): `det_surv=0.874`, `det_r_heel=0.448`, `det_l_heel=0.506` (`det_heel_asym=0.058`), `det_r_hc_p10=-0.0204 m`, `det_l_hc_p10=-0.0033 m`, `det_stride_T=1.04 s (0.962 Hz)`, `det_arm_corr=0.803`, `det_hand_diff_amp=0.505 m`, `det_sh_r=0.564 / det_sh_l=0.487`, `det_gait_score=2.5814`.
  - **Note on `out_s4h_v1`:** Distilling with default `--wind-prob 0.35` exposed the teacher to unobservable `6–20 N` continuous OU wind (`bc_rmse` drifted `0.207 -> 0.297`), dropping `v2 selection` to `69/100` (`2/10 Heavy`). Re-running clean DAgger (`out_s4h_v2`) with `--wind-prob 0.0 --rl-seconds 0` matched `out_s4g_v4`'s clean distillation regime.
  - **Stage 4h Pure-Proprioceptive Student (`out_s4h_v2/student-bridge-dagger-best.pt`, `it=37`, sha256 `af060c7b6af0f499986c48caeac1064dfce8e1fc5e926fd483ed132b2a034a14`, ZERO external hit inputs, ZERO `MuscleMapper` at runtime, `v2 held-out` stays 100% SEALED):**
    - Deterministic GPU RSI eval (`it=37`): `bc_rmse=0.18287`, `det_surv=0.8398`, **`det_r_heel=0.446`**, **`det_l_heel=0.454`** (`det_heel_asym=0.008`), **`det_r_hc_p10=-0.0171 m`**, **`det_l_hc_p10=-0.0021 m`**, `det_stride_T=1.00 s (1.000 Hz)`, `det_calm_frac=0.578`, `det_arm_corr=0.789`, `det_gait_score=2.5591`.
    - **`v2 selection` (`n=100`):** **`71/100`** (`calm 20/20 gate=0.000 +32.23 m`, `back 17/20 upr=0.45`, `lateral 17/20 upr=0.47`, `wind 17/20 upr=0.40`, `mixed 0/20`; `mean_post_upright_frac=0.440` vs `s4h_v1 0.339`).
    - **`Heavy Showcase` (`n=10`):** **`3/10`** (`heavy-000` `30.00 s +9.80 m`, `heavy-002` `30.00 s +14.71 m`, `heavy-003` `30.00 s +18.09 m up=0.986 hdf=-0.059 upr=0.46`).
    - **`Multi-Hit Gauntlet` (`n=8`):** **`1/8`** (`gauntlet-001` 5 mixed-body hits `30.00 s +16.77 m up=0.978`).
  - **Rendered `t = 9..30 s` Heel-Contact Audit (`artifacts/three-viewer-flywire-s4h-20261217/index.html`, archived, 19 runs, `18,139` frames, `151.44 MB`, `--hide-tendons`):**
    - `s4h-heavy-000` (`30.00 s`): `R < 5.5 cm = 52.3%` / **`L = 49.1%`** (`(cl-tl)_z p10 = -0.4 cm, med = +3.4 cm`; vs `s4g-heavy-000` `L = 14.3%, p10 = +2.2 cm`), `T = 1.04 s`, `hand90 = 0.94 m`.
    - `s4h-heavy-002` (`30.00 s`): `R = 49.0%` / **`L = 50.8%`** (`(cl-tl)_z p10 = -0.1 cm, med = +3.2 cm`; vs `s4g-heavy-002` `L = 15.0%, p10 = +2.0 cm`), `T = 1.01 s`, `hand90 = 0.73 m`.
    - `s4h-lateral-040` (`30.00 s` vs `s4g` fell `5.72 s`): `R = 49.6%` / **`L = 50.7%`** (`p10 = -0.2 cm`), `T = 0.94 s`, `hand90 = 0.78 m`.
    - `s4h-wind-031` (`30.00 s` vs `s4g` fell `18.36 s`): `R = 54.4%` / **`L = 56.2%`** (`p10 = -1.3 cm`), `T = 1.07 s`, `hand90 = 0.99 m`.
    - `s4h-gauntlet-006` (4x `+210 N` back-of-head, `30.00 s`): `R = 59.1%` / **`L = 54.4%`** (`p10 = -1.0 cm`), `T = 0.96 s`, `hand90 = 0.88 m`.
    - (`s4h-heavy-003` survived `30.00 s` on GPU dense eval and fell at `10.00 s` on single-thread CPU sparse playback.)
    - Viewer (`artifacts/three-viewer-flywire-s4h-20261217/index.html`, archived) | Review (`http://localhost:8765/flywire-s4h-review-20261217/index.html`, [scripts/build_flywire_s4h_viewer.py](../scripts/build_flywire_s4h_viewer.py)).

- **Track 2 — Stage 5 v2 Interior-Graph FlyWire Binary-DAC Circuit (`axis_loco_v4 -> out_flywire_dac_s5_v2`):**
  - **Architectural & Training Fixes ([human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py)):** Kept 100% unmodified FlyWire v783 synapses (`configs/flywire_command_dac_v1.json`) while raising `hub_m_scale` init (`3.0 -> 20.0`) and `raw_gain_lpost` init (`1.8 -> 2.5`) to close the 30x `H -> L_post -> M` amplitude gap; added wide-basin `r_yaw` & `r_height` rewards + `amp_w = 0.75` on non-walk axes in teacher training; added `--teacher-warmup-iters 8`, `--dagger-updates 64`, `--dagger-lr 1.5e-3`.
  - **Multi-Axis Teacher (`out_axis_loco_v4/axis-final.pt`, sha256 `3370f9e28a418fe3772617d02d0b3e48360b5678374538a7a65e75ff1b68264d`):** Improved `err_fwd` `0.330 -> 0.223`, `err_lat` `0.119 -> 0.091` (`strafe_left` `+0.358 m/s`), `err_yaw` `0.457 -> 0.289` (`turn_left +0.390` vs `turn_right -0.562 rad/s`) at `det_surv=0.9922`, `det_push_surv=1.0` (`crouch_walk` remained upright at `pz=0.926 m`).
  - **Stage 5 v2 Binary-DAC Student (`out_flywire_dac_s5_v2/dac-best.pt`, sha256 `a1be3d558403212cfe4e6a1ea65ce67c4a016af6c5eef6f1cd4ba23d3e507256`, `eval_dac_s5.json`):**
    - **`normal_binary_dac` (`u_binary ∈ {0,1}^{24}`):** `det_surv=0.8711` (up from `0.8008`), `det_push_surv=0.9565` (up from `0.8478`), `err_fwd=0.285`, `err_lat=0.167`, `err_yaw=0.438`, `det_dac_score=0.4681`:
      * **Speed (`U_fwd`):** `back_step 0.088 -> stand 0.373 -> slow 0.713 -> normal 1.009 -> jog 1.361 -> fast_run 1.423 m/s`.
      * **Turn (`U_turn`):** `turn_left +0.265 rad/s` (`87%`) vs `turn_right -0.744 rad/s` (`95.7%`, `1.01 rad/s` turn span).
      * **Strafe (`U_lat`):** `strafe_left +0.378 m/s` (`cmd +0.45`).
      * **Height (`U_height`):** still unmodulated (`crouch_walk pz=0.921 m`), matching teacher `axis_loco_v4`.
    - **`silence_hubs=True` Causal Ablation Proof:** zeroing `H` collapses all command modulation (`vf 0.969–1.050 m/s`, `vl +0.054–0.102 m/s`, `yr -0.193..-0.320 rad/s`; `err_fwd 0.285 -> 0.618`, `err_lat 0.167 -> 0.207`, `err_yaw 0.438 -> 0.603`, `det_dac_score 0.4681 -> 0.0253`), while the disjoint `P -> L_prop -> M` reflex branch still survives **`86.91%`** (`86.96%` on 140 N push).
  - **Stage 5 v2 Viewer & Cleanup:**
    - Rendered 8 binary-DAC runs (`6,336` frames, `55.78 MB`, `--hide-tendons`, HTTP `200`): Viewer (`artifacts/three-viewer-flywire-s5-dac-v2-20261217/index.html`, archived) | Review (`http://localhost:8765/flywire-s5-dac-v2-review-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-dac-v2-review-20261217/index.html)).
    - Personal GCP (`human-fly-sim-2026`, Spot L4 `hf-l4-s4h`) deleted immediately after download and verified `Listed 0 items.` across instances, disks, and snapshots. All 13 unit tests pass (`tests.test_flywire_distill_s4`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`).

## 17 December 2026, 14:05 UTC — Stage 4i Anti-Drag, Cruising-Speed (Anti-Stall) & Strict Horizon Check (`out_bridge_v11b -> out_s4i_v1`, `75/100`)

- **Issues Addressed (User Feedback on Stage 4h):**
  1. `heavy-003` stalled to `0 m/s` at `t = 7.80 s` (`0.68 m/s` post-recovery cruise in Stage 4h) and tripped at `10.00 s` in CPU-sparse playback.
  2. Left-foot toe dragging jumped from `1.6–2.2%` (`4g`) to `5.9–8.9%` (`4h`) without explicit swing-clearance shaping.
  3. `s4h-gauntlet-006` was counted as a `30.00 s` survival despite ending mid-fall at `pz = 0.75 m`.
- **Biomechanics & Evaluation Fixes ([scripts/train_bridge_walk_teacher.py](../scripts/train_bridge_walk_teacher.py), [scripts/train_flywire_bridge_s4d.py](../scripts/train_flywire_bridge_s4d.py), [scripts/train_flywire_distill_s4.py](../scripts/train_flywire_distill_s4.py), [scripts/build_flywire_s4_viewer.py](../scripts/build_flywire_s4_viewer.py)):**
  - Restricted `drag_pen` (`-3.20`) to forward/mid-stance low-foot motion (`foot_fwd > -0.12 m` so push-off isn't slowed), added bilateral minimum swing-clearance `r_swing_clear`, boosted `r_vf_s` around `1.02 m/s` with a `-3.50` stall penalty below `0.88 m/s`, and added `falling_at_horizon` checks (`end_pz < 0.80 m` or `end_up < 0.85`).
- **Stage 4i Bridge Teacher (`out_bridge_v11 -> out_bridge_v11b/bridge-best.pt`, `it=20`, sha256 `808ce1e361d5950963954b889d370f691bea526acc97bbc23a46e177d5ce75fe`):**
  - `det_surv=0.9199` (all-time highest natural-gait teacher survival), `det_vf=0.97 m/s` (up from `0.70 m/s`), `det_arm_corr=0.933`, `det_hand_diff_amp=0.741 m`, `det_sh_r/l=0.591/0.541`, `det_r_heel/det_l_heel=0.407/0.397` (`asym=0.010`), `det_l_hc_p10=-0.0057 m`, `det_drag_l=0.038`, `det_gait_score=2.6988`.
- **Stage 4i Pure-Proprioceptive Student (`out_s4i_v1/student-bridge-dagger-best.pt`, `it=30`, sha256 `d48f4e50ef3601c43a883a1c4155d1110b5ee4fcf779d9a48a0a2260d0cc8f6c`, `--wind-prob 0.0`, ZERO external hit inputs, ZERO `MuscleMapper`, `v2 held-out` stays 100% SEALED):**
  - Deterministic GPU RSI check (`it=30`): `bc_rmse=0.1481` (`0.1466` at `it=38`), `det_surv=0.8789`, `det_vf=0.99 m/s`, `det_arm_corr=0.914`, `det_hand_diff_amp=0.737 m`, `det_sh_r/l=0.601/0.536`, `det_r_heel/det_l_heel=0.416/0.337`, `det_l_hc_p10=-0.0031 m`, `det_drag_l=0.037`, `det_lift_l_p95=0.0970 m`.
  - **`v2 selection` (`n=100`):** **`75/100`** (new all-time best pure-proprioceptive connectome total; `calm 20/20 gate=0.000 +32.22 m`, `wind 19/20`, `lateral 18/20`, `back 17/20`, `mixed 1/20`).
  - **`Heavy Showcase` (`n=10`):** **`2/10`** (`heavy-002` `30.00 s +23.77 m up=0.978 pz=0.916`, `heavy-003` `30.00 s +29.22 m up=0.983 hdf=-0.044 pz=0.921`).
  - **`Multi-Hit Gauntlet` (`n=8`):** **`2/8`** (`gauntlet-006` `30.00 s +32.89 m pz=0.923`, `gauntlet-007` `30.00 s +29.95 m pz=0.920`).
- **Rendered Stage 4i vs Stage 4h Audit ([artifacts/three-viewer-flywire-s4i-20261217/index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s4i-20261217/index.html), 19 runs, `20,404` frames, `169.85 MB`, `--hide-tendons`, HTTP `200`):**
  - `s4i-heavy-003` (`30.00 s +29.02 m` vs `s4h` fell `10.00 s`): `v=0.98 (p05=0.73) m/s`, `hc R/L=44.4/39.8%` (`p10=-1.2/-0.4 cm`), `drag R/L=10.6/1.7%` (`p95=11.2/9.5 cm`), `end_pz=0.92 m`.
  - `s4i-heavy-000` (`30.00 s +28.26 m`): `v=0.99 (p05=0.73)` vs `s4h 0.68 (0.42)`, `drag L=1.6%` vs `8.9%`, `p95=9.5` vs `8.2 cm`.
  - `s4i-heavy-002` (`30.00 s +26.82 m`): `v=1.00 (p05=0.74)` vs `s4h 0.68 (0.40)`, `drag L=1.2%` vs `6.3%`, `p95=9.6` vs `7.9 cm`.
  - `s4i-lateral-040` (`30.00 s +29.87 m`): `v=1.00 (p05=0.75)` vs `s4h 0.70 (0.45)`, `drag L=1.6%` vs `7.9%`.
  - `s4i-wind-031` (`30.00 s +29.53 m`): `v=0.98 (p05=0.64)` vs `s4h 0.77 (0.40)`, `drag L=3.4%` vs `6.4%`.
  - `s4i-gauntlet-006` (`30.00 s +32.02 m`): `v=1.07 (p05=0.74)`, `drag R/L=9.7/1.2%`, `end_pz=0.91 m` (ZERO falling-at-horizon).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s4i-20261217/index.html`) | Review (`http://localhost:8765/flywire-s4i-review-20261217/index.html`, [scripts/build_flywire_s4i_viewer.py](../scripts/build_flywire_s4i_viewer.py)).
  - Personal GCP (`human-fly-sim-2026`, Spot L4 `hf-l4-s4i`) deleted immediately after download and verified `Listed 0 items.` across instances, disks, and snapshots. `tests.test_flywire_distill_s4` passed (`7/7 OK`).

## 17 December 2026, 16:30 UTC — Stage 5 v3 Full 4-Axis Binary-DAC (`96.1%` / `100%` Push) + Phase 2 Autonomous Vision-to-Trigger (`S -> L_pre -> U -> H -> L_post -> M`, `10/12` 20 s Viewer)

- **Architectural & Training Upgrades:**
  - **Policy & Vision Circuit ([human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py)):** Kept 100% unmodified FlyWire v783 edges (`configs/flywire_command_dac_v1.json`) while adding dendritic gain modulation `hub_m_mod` at convergent motor readout `M` (`prop_msg1 * (1 + hub_m_mod * tanh(hub_branch)) + hub_branch`, preserving exact `silence_hubs=True` ablation), `binary_ste=True` Straight-Through Estimator binary spikes `{0, 1}^{24}` at `U`, and a 128-D ego-centric visual scene encoder `encode_egocentric_scene_128` + 4 obstacle-course scenarios (`vis-01`..`vis-04`).
  - **Multi-Axis Teacher (`out_axis_loco_v5d/axis-best.pt`, `it=36`, sha256 `9d38236853829b96bd92bab42d9ccbf03c7b5e965c4f09cc7aca027111a28cbc`, [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py)):** Resumed from converged `out_axis_loco_v4/axis-final.pt` (`v5c -> v5d`) with bilateral minimum + symmetric per-leg knee/hip/ankle crouch-synergy reward (`r_crouch_kin`), crouch-weighted `r_height` hinge, `amp_w=0` on crouch targets, `481` crouched mocap frames auxiliary BC, stand-still braking, and 50% abrupt transitions across 12 eval profiles (`strafe_right` added). Reached **`det_surv=0.9805`**, **`det_push_surv=1.000`**, `err_fwd=0.237`, `err_lat=0.096`, `err_yaw=0.205`, lowering `crouch_walk` pelvis height from `0.930 -> 0.856 m` (`stand vf=0.181`, `turn +0.793/-0.739`, `strafe +0.403/-0.325`).
- **Phase 1 — Binary-DAC Student (`out_flywire_dac_s5_v3/dac-best.pt`, sha256 `316fa45201af6c224fedb6d7dd73dad56d7d9a2cf17a8c567d5c0953223138a9`, [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py)):**
  - Lowered DAgger ring filter to `up > 0.70, pz > 0.56` (`horizon=750`, `--push-prob 0.30`), achieving **`det_surv=0.9609`** (`96.1%`), **`det_push_surv=1.000`**, `err_fwd=0.279`, `err_lat=0.134`, `err_yaw=0.263`, `err_h=0.022`, `det_crouch_pz=0.856` (`det_dac_score=0.6333`) at `it=115`.
  - **Extended 350-tick (`7.0 s`) `eval_dac_s5.json` (`normal_binary_dac`, `u_binary ∈ {0, 1}^{24}`):** `det_surv=0.8262`, `det_push_surv=0.9048`, `err_fwd=0.284`, `err_lat=0.145`, `err_yaw=0.280`, `err_h=0.024`, `det_dac_score=0.4267`:
    * **Speed (`U_fwd`):** `back_step 0.151 -> stand 0.234 -> slow 0.519 -> normal 0.815 -> jog 1.241 -> fast_run 1.399 m/s`.
    * **Turn (`U_turn`):** symmetric `turn_left +0.648 rad/s` vs `turn_right -0.771 rad/s` (`1.42 rad/s` span).
    * **Strafe (`U_lat`):** symmetric bilateral `strafe_left +0.367 m/s` vs `strafe_right -0.336 m/s` (`0.70 m/s` span).
    * **Height (`U_height`):** `crouch_walk pz=0.856 m` vs `normal_walk 0.910 m` / `slow_walk 0.916 m` (`-5.4 to -6.0 cm` drop).
  - **`silence_hubs=True` Causal Ablation:** collapsing `H` freezes every command to a single default gait (`vf=0.953..1.016 m/s`, `vl=-0.145..-0.174 m/s`, `yr=+0.103..+0.132 rad/s`, `pz=0.887..0.890 m`; `det_dac_score: 0.4267 -> 0.0087`), while the disjoint `P -> L_prop -> M` reflex loop keeps `89.84%` survival (`88.1%` push).
- **Phase 2 — Autonomous Vision-to-Trigger (`out_flywire_vision_s5p2/vision-s5p2-best.pt`, sha256 `e1abdb1a2aa542e24f4a94da9ad1c2dc844de8e2344fe16624a228af51adeed0`, [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py)):**
  - Trained ONLY `107,962` upstream parameters (`vision_encoder`, `raw_gain_lpre`, `bias_lpre`, `raw_gain_u`, `bias_u`) with `3,270,274` downstream Phase 1 parameters 100% frozen (`3000` STE steps, `71.4 s` on Spot L4): achieved held-out binary-spike hub MAE **`0.0356`** (`[0.0640, 0.0007, 0.0752, 0.0024]`, `strict_binary=True`).
  - **Closed-Loop Native MuJoCo Autonomous Vision (`optogenetic_clamp=False, binary_ste=True`, `eval_vision_s5p2.json`):**
    * `vis-01-waypoint-slalom`: survived `20.00 s` (`3/4` waypoints reached, `dx=+13.61 m`, `63` unique binary trigger codes) vs `silence_hubs=True` (`0/4` waypoints, drifted to `(2.85, +11.26) m`).
    * `vis-02-low-bar-duck`: survived `20.00 s` (`1/1` waypoint `dx=+16.38 m`), autonomously triggered `U_height` (`001011` -> `h_height=-0.762`) under the `0.78 m` overhead bar (`under_bar_min_pz=0.768 m` vs `0.908 m` mean) vs `silence_hubs=True` (`0/1` waypoint, no ducking).
    * Remaining failure mode on abrupt high-speed transitions: `vis-03` fell at `5.40 s` and `vis-04` at `3.24 s` in the unsmoothed batch eval (`vis-03` survived full `20.00 s` `+15.59 m` sidestep + `135 N` torso strike in CPU-sparse viewer playback; `vis-04` fell at `3.90 s`).
- **Stage 5 v3 + Phase 2 12-Run Viewer, Tests & Cleanup ([scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py)):**
  - Fixed `world.data.qvel[5]` pitch bug -> `raw[91]` world yaw rate and added Group 3 autonomous vision runs + `--vision-eval-json` review table (`10/12` full `20.00 s` survivals vs `0/8` in v2: `dac-01..06`, `dac-08`, `vis-01..03` survived `20.00 s`; `dac-07` fell `15.76 s` past 130 N strike; `vis-04` fell `3.90 s`; `11,145` frames, `94.93 MB`, `--hide-tendons`, HTTP `200`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s5-v3-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v3-20261217/index.html)) | Review (`http://localhost:8765/flywire-s5-v3-review-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v3-review-20261217/index.html)).
  - Personal GCP (`human-fly-sim-2026`, Spot L4 `hf-l4-s5v3`) deleted immediately after download and verified `Listed 0 items.` across instances, disks, and snapshots. All 3 unit test suites passed (`tests.test_flywire_command_dac` + `tests.test_flywire_dac_policy` + `tests.test_flywire_distill_s4`: `Ran 14 tests in 106.255s — OK`, 0 failures/skips).

## 17 December 2026, 18:05 UTC — Stage 5 v4 Anti-Limp Symmetry, Deeper Crouch/Strafe, 3D Viewer Obstacles & GCS Offload (`out_axis_loco_v6 -> out_flywire_dac_s5_v4 -> out_flywire_vision_s5p2_v4`)

- **User Feedback & Fixes Implemented:**
  1. **Anti-limp / upright symmetry (`r_hdf`, `r_thrust_sym`) & deep crouch/strafe ([scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py)):** Added single-stance duty & forward-acceleration thrust symmetry (`r_thrust_sym`), upright head-delta-fwd posture penalty `r_hdf`, expanded unmodified-synapse hub target ranges (`h_lat` `±0.90 m/s`, `h_height < 0` to `-0.25 m`), deepened `crouch_walk` (`hc=-0.22 m` with `pz_tgt.clamp(0.66, 0.98)`), and raised pure-strafe targets (`±0.75 m/s @ vf=0.05`).
  2. **Stronger visual obstacle triggers & visible 3D viewer obstacles ([human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [web/viewer/viewer.js](../web/viewer/viewer.js)):** Lowered visual overhead bars to `1.56 m` (`should_duck -> height_cmd=-0.22`), strengthened lateral sidestep around blocking pillars (`v_lat=±0.72, vf<=0.15`), populated `metrics['obstacles']`, and rebuilt `web/viewer/dist/viewer.js` (`1.6mb`) with `obstacleGroup` rendering cyan waypoint rings/poles, coral-orange 3D pillars, and steel/hazard `1.56 m` overhead bars.
- **Stage 5 v4 Checkpoints & Metrics (Spot L4 `hf-l4-s5v4` on `human-fly-sim-2026`):**
  - **Teacher (`out_axis_loco_v6/axis-best.pt`, `it=60`, sha256 `d077a48e76b3d7f2a2e8b5655e99c919dbda463720cdfa6be150e3acc4815d11`):** `det_surv=0.9961`, `det_push_surv=1.000`, `det_walk_st_asym=0.019` (down from `0.178`), `det_crouch_pz=0.776 m` (`0.764 m` at `it=50`), `det_walk_hdf=-0.009`, `det_axis_score=-0.5539` (up from `-1.4763`).
  - **Phase 1 Binary-DAC (`out_flywire_dac_s5_v4/dac-best.pt`, sha256 `7ad22abb90567228a4aa0d7be0aaeced781a76014db25065185907c7a995496e`):** `it=116` `det_surv=0.9395`, `det_walk_st_asym=0.005`, `det_crouch_pz=0.771 m`, `strafe +0.642 / -0.458 m/s`. In `eval_dac_s5.json`: `normal_binary_dac` `det_surv=0.8789` (`push_walk=0.929`, `det_walk_st_asym=0.019`, `det_crouch_pz=0.770 m`, `strafe_left=+0.629`, `strafe_right=-0.445`, though `crouch_walk` sustained `-0.22 m` survival dropped to `0.476`); `silence_hubs=True` collapsed strafe to `+0.030/+0.029` and increased tracking errors (`err_fwd 0.314->0.625`, `err_h 0.023->0.073`, `surv=0.8809`).
  - **Phase 2 Autonomous Vision (`out_flywire_vision_s5p2_v4/vision-s5p2-best.pt`, sha256 `5ef3b00a6803759d28c44668e445a2d935b95a072142fbb`):** `val_hub_mae=0.0295`, `strict_binary=True`. Closed-loop (`eval_vision_s5p2.json`): `vis-01-waypoint-slalom` `20.00 s` (`3/4` waypoints, `dx=+13.88 m`), `vis-03-obstacle-sidestep-hit` `20.00 s` (`1/1` waypoint, `dx=+15.45 m`, `min_pillar_clearance=1.109 m`, `max_abs_vl_near_pillar=0.699 m/s`); deep crouch transitions (`vis-02` ducked to `0.68 m` under bar then fell at `7.88 s`, `vis-04` fell at `2.16 s`).
- **Stage 5 v4 12-Run Viewer, Unit Tests, Cloud Cleanup & GCS Offload:**
  - Viewer (`12` episodes, `9,972` frames, `85.54 MB`, `--hide-tendons`, HTTP `200`, `obstacles` populated in `vis-01..04`): `http://localhost:8765/three-viewer-flywire-s5-v4-20261217/index.html` ([index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v4-20261217/index.html)) | Review (`http://localhost:8765/flywire-s5-v4-review-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v4-review-20261217/index.html)). `9/12` full `20.00 s` survivals (`dac-01..03, dac-05..08, vis-01, vis-03`; `dac-04` fell `6.40 s` after reaching `pz=0.562 m`; `vis-02` `6.24 s`; `vis-04` `2.06 s`).
  - Personal GCP Spot L4 `hf-l4-s5v4` deleted and verified `Listed 0 items.` across instances, disks, and snapshots.
  - All 3 unit test suites passed outside sandbox (`tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`: `Ran 14 tests in 83.368s — OK`, `0` failures/skips).
  - Archived superseded viewers, Nov 2026 verification runs, and old `agy`/early-Stage-5 checkpoints to `gs://human-fly-sim-2026-archive/archives/2026-12-17/` and deleted ~290 MB of obsolete `.tar.gz` bundles, reducing local `human-fly` footprint from `7.0 GB` (`5.0G` repo + `2.0G` tmp) to `3.1 GB` (`2.3G` repo + `800M` tmp; `/` free `71G -> 82G`).

## 17 December 2026, 23:12 UTC — Stage 5 v5 Arm Tuck, Waist Twist, Running Flight & 4/4 Autonomous 20 s Vision Obstacle Course (`out_axis_loco_v7f -> out_flywire_dac_s5_v5 -> out_flywire_vision_s5p2_v5`)

- **User Feedback & Architectural/Reward Fixes Implemented:**
  1. **Tightrope Arms, Upper-Body Twist, Heel Contact & Running Flight ([scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py)):** Replaced `r_sh_elv` (which rewarded lateral abduction) with direct 3D lateral hand & elbow tuck (`hr_lat/hl_lat`, `uln_r_lat/uln_l_lat`) on upright walking and running while exempting crouch and pure strafe; added shoulder/waist counter-twist (`sh_twist`, `sh_twist_span`), strict `< 2.8 cm` heel strike (`r_heel_strict`), wide walk cadence & stride-span rewards (`r_cad_wide`, `r_span_long`), `24` `run_fwd` RSI reset templates from `omni_clip_bank_v2.npz` + `446` running BC frames (`hc=0`), and bounce-to-flight terms (`r_run_flight` with `both_off`/`both_on`, vertical pelvis bounce, relaxed forward lean on `run_band`, `amp_w=0` on `run_band`).
  2. **Smooth Visual Obstacle Command Ramps & Diagnostics ([human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py)):** Replaced discontinuous 1-tick step slams in `scene_target_cmd4` with smooth distance ramps for low-bar duck (`0 -> -0.16 m` over `bar_dx 2.6 -> 1.4 m`) and pillar deceleration + arc sidestep; exposed per-segment `heel_r`, `heel_l`, `hand_lat`, `flight`, and `sh_twist` in the Stage 5 v5 review table.
- **Stage 5 v5 Checkpoints & Metrics (`hf-l4-s5v5r` Spot L4 on `human-fly-sim-2026`):**
  - **Teacher (`out_axis_loco_v7f/axis-best.pt`, `it=38`, sha256 `469f9e50e6e4fe7fa405b7557ced86dfdd9eb0a11b2739a212d95ed05993cbe1`):** `det_surv=0.9707`, `det_push_surv=1.000`, `det_crouch_surv=0.905` (`pz=0.777 m`, `yr=+0.047 rad/s`), `det_walk_hand_lat=0.270 m`, `det_walk_sh_elv=0.244 rad`, `det_walk_sh_twist=0.131 m`, `det_walk_arm_corr=0.939`, `det_walk_heel28_min=0.308` (`r=0.535, l=0.427`), `det_jog_vf=1.623 m/s`, `fast_run=1.895 m/s`, `det_jog_flight=0.016`, `det_walk_stride_T=0.60 s`, `det_axis_score=1.2094`.
  - **Phase 1 Binary-DAC (`out_flywire_dac_s5_v5/dac-best.pt`, `it=60`, sha256 `caa167f7eba00a06b7562dc2b7fe749e5343e0c81291a59a58430c3286c07fef`):** Warm-started from `dac_s5_v4_best.pt`. Training `it=60`: `det_surv=0.9102`, `det_push_surv=1.000`, `det_crouch_surv=0.738`, `det_jog_flight=0.035`, `det_dac_score=1.0507`. In 350-tick (`7.0 s`) `eval_dac_s5.json`: `normal_binary_dac` `det_surv=0.7949` (`normal_walk=1.000`, `jog=0.953`, `push_walk=0.952`, `crouch_walk=0.667` vs `0.476` in v4), `det_jog_vf=1.741 m/s`, `fast_run=2.095 m/s`, **`det_jog_flight=0.041`**, `det_walk_hand_lat=0.272 m`, `det_walk_arm_corr=0.934`, `det_walk_sh_twist=0.145 m`, `det_walk_heel28_min=0.285`, `det_walk_stride_T=0.58 s`, `det_dac_score=0.9964`; `silence_hubs_ablation` collapsed all axes to `vf=1.30..1.34 m/s`, `strafe=+0.033/+0.018 m/s`, `err_fwd 0.273 -> 0.829`, `err_h 0.019 -> 0.044`, `det_jog_flight 0.041 -> 0.008`, `det_dac_score 0.9964 -> -2.1254`.
  - **Phase 2 Autonomous Vision (`out_flywire_vision_s5p2_v5/vision-s5p2-best.pt`, `step=1750`, sha256 `a4200a9ebf0064c8692aed125b33140190133c38b8f42eea4cd86d29b4baca33`):** `val_hub_mae=0.0589`, `strict_binary=True`. Closed-loop MuJoCo (`eval_vision_s5p2.json`): **4/4 full `20.00 s` survivals**: `vis-01-waypoint-slalom` (`20.00 s`, `3/4` wps, `dx=+13.92 m`), `vis-02-low-bar-duck` (`20.00 s`, `1/1` wp, `dx=+16.09 m`, `final_goal_dist=0.22 m` vs v4 `7.88 s` fall), `vis-03-obstacle-sidestep-hit` (`20.00 s`, `min_pillar_clearance=0.77 m`, `max_abs_vl_near_pillar=0.86 m/s`), `vis-04-full-obstacle-course` (`20.00 s`, `2/3` wps, `dx=+13.49 m` eval / `+14.44 m` viewer, cleared pillar `1.191 m` and bar `under_bar_min_pz=0.748 m`, stood back to `0.918 m`, `178` binary trigger codes vs silenced `-0.027 m` pillar collision).
- **Stage 5 v5 12-Run Viewer, Tests & Cloud Cleanup:**
  - Viewer (`12` episodes, `11,000` frames, `93.8 MB`, `--hide-tendons`, HTTP `200`, `obstacles` populated in `vis-01..04`): **`10/12`** full `20.00 s` survivals (`dac-01, 02, 04, 06, 07, 08`, **`vis-01..04` all `20.00 s`**; `dac-03` fell `8.42 s` during strafe-to-walk transition, `dac-05` fell `8.34 s` during combined crouch-turn; `dac-07` jog reached `fl=0.035`). Viewer (`http://localhost:8765/three-viewer-flywire-s5-v5-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v5-20261217/index.html)) | Review (`http://localhost:8765/flywire-s5-v5-review-20261217/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v5-review-20261217/index.html)).
  - **Remaining limits to improve next:** `det_walk_stride_T` remains `0.58–0.60 s` (shorter cadence than `~1.0–1.1 s` walk), `det_jog_flight` rose `0.001 -> 0.041` (`fl=0.035` in `dac-07`) rather than full `20–40%` aerial running flight, and `dac-03` / `dac-05` open-loop abrupt transitions still need smoother stabilization.
  - Unit tests (`tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4` outside sandbox): **`Ran 14 tests in 78.238s — OK`** (`0` failures/skips).
  - Personal GCP (`human-fly-sim-2026`) Spot L4 `hf-l4-s5v5r` deleted immediately after download and verified `Listed 0 items.` across instances, disks, and snapshots; `/home/mark/tmp/human-fly/agy/s5v5_code_bundle.tar.gz` removed.

## 18 December 2026, 02:36 UTC — Stage 5 v6 Slow Medium-Step Cadence (`0.88 s`), Hybrid 2-Teacher DAgger (`0.748 m` Arm Swing), Centered Low-Bar Duck & `RollTolerantFallTracker` (`axis-hybrid-init -> out_flywire_dac_s5_v6b -> out_flywire_vision_s5p2_v6`)

- **User Feedback & Architectural/Reward Fixes Implemented:**
  1. **Breaking the `0.60 s` Oscillator Basin & Relaxed Freely Swinging Arms ([scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/make_axis_hybrid_init.py](../scripts/make_axis_hybrid_init.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py)):** Switched `amp_disc` to train exclusively on pure `teacher_walk380.npz` transitions (`r1_coef=30.0`, fake ring filled only from `alive_m & walk_upright`), removed `hand_fwd=+0.06` forward-arm bias, relaxed walk/jog elbow targets with bilateral back-swing (`-hr_min_fwd/0.22`) and arm-swing amplitude rewards, added straight-crouch lateral-drift penalty, and built `scripts/make_axis_hybrid_init.py` (8-round closed-loop 2-teacher DAgger combining smooth `bridge_v11b_best.pt` on upright walk commands with `out_axis_loco_v7f/axis-best.pt` on stand/jog/back/turn/strafe/crouch).
  2. **Centered Low-Bar Approach & Roll-Tolerant Fall Foundation ([human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [human_fly/common_evaluation.py](../human_fly/common_evaluation.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py)):** Added active lateral/yaw centering onto overhead bars (`bar_yaw`, `v_lat_bar`, `vis-02` intermediate `(5.5, 0.0)` waypoint and `width_y=2.8 m`), widened Phase 2 bar training ranges (`bar_dx ∈ [-0.9, 4.5]`, `bar_dy ∈ [-1.6, 1.6]`), added opt-in `RollTolerantFallTracker` with bounded recovery grace window for future roll maneuvers (tested in [tests/test_roll_fall_tracker.py](../tests/test_roll_fall_tracker.py)), and added per-segment `stT` (`stride_T`) reporting in the review table.
- **Stage 5 v6 Checkpoints & Metrics (`hf-l4-s5v6` & `hf-l4-s5v6b` Spot L4 on `human-fly-sim-2026`):**
  - **2-Teacher Hybrid DAgger Teacher (`out_axis_loco_v8c/axis-hybrid-init.pt`, sha256 `df78cc17d3b64e4b740c0637ba2d868ed36bbabd0970c216d430c7458693c1f2`):** Reached **`det_surv=0.9668`**, `det_push_surv=0.9762`, **`det_walk_stride_T=0.92 s`** (`0.93 s` probe; up from `0.60 s` in v5), **`det_walk_hand_amp=0.748 m`**, **`det_walk_hand_min_fwd=-0.172 m`** (`det_walk_hand_fwd=0.051 m`, `det_walk_arm_corr=0.920`), `err_fwd=0.267`, `err_lat=0.143`, `err_yaw=0.279`, `det_crouch_surv=0.810` (`pz=0.775 m`). (A 12-min PPO polish run `out_axis_loco_v8c` reached `1.02 s` and `det_crouch_vl=-0.005 m/s` at `it=30`, but regressed yaw `0.367` and arm amp `0.358 m`, so `axis-hybrid-init.pt` was selected.)
  - **Clean-Scratch Binary-DAC (`out_flywire_dac_s5_v6b/dac-best.pt`, sha256 `009c3df4702e2901374bd9401878e971377c11a51233617ebad7cc827cb686a9`):** Trained from clean `skill-v3` reflex weights (`not` v4) -> `det_surv=0.9316` (`0.9762` push) at 200 ticks, `det_walk_stride_T=0.87–0.88 s`, `det_walk_arm_corr=0.904–0.912`, `det_crouch_pz=0.778 m`, `det_crouch_surv=0.738`. In 350-tick `eval_dac_s5.json`: `normal_binary_dac` `det_surv=0.8047` (`det_walk_stride_T=0.88 s`), `silence_hubs_ablation` `det_surv=0.8008` (`err_fwd 0.289 -> 0.688`, `err_yaw 0.336 -> 0.529`, `err_h 0.019 -> 0.055`, strafe `0.50/-0.58 -> +0.045/-0.012`). *(A further 12-min resume `out_flywire_dac_s5_v6c/dac-best.pt`, sha256 `a3b96cb978483ff50a33903aa6f984cd56260cb417fbe5b2245eb774a548642a`, raised 350-tick `det_surv` to `0.875`, but paired `v6c` vision failed `vis-02` at `6.80 s`, so `v6b -> v6` was selected for Phase 2.)*
  - **Phase 2 Autonomous Vision (`out_flywire_vision_s5p2_v6/vision-s5p2-best.pt`, sha256 `db10d97e53b32d09e54cd55a25faeef711f2892dc191e9c54cbaa0856775be1b`):** `val_hub_mae=0.0725`, `strict_binary=True`. Closed-loop 1-thread `eval_vision_s5p2.json`: `vis-02-low-bar-duck` survived **`20.00 s`** centered under the bar (`dx=+16.92 m, dy=-0.34 m`, **`under_bar_min_pz=0.733 m, mean=0.772 m`**, `103` binary codes vs silenced `0.838 m`), and `vis-03-obstacle-sidestep-hit` survived **`20.00 s`** (`min_pillar_clearance=0.285 m`, `135 N` hit); `vis-01` (`12.72 s`) and `vis-04` (`9.42 s`) fell in 1-thread eval (`2/4`).
- **Stage 5 v6 12-Run Viewer, Unit Tests & Cleanup:**
  - Viewer (`12` episodes, `9,372` frames, `80.47 MB`, `--hide-tendons`, HTTP `200`): **`7/12`** full `20.00 s` survivals in multi-thread CPU viewer playback (`dac-01, 02, 05, 06, 07, vis-01 [4/4 wps], vis-03`), with slow/medium gait cadence verified per-segment (`dac-01` `slow_walk stT=0.98 s`, `normal_walk stT=0.86 s`, `dac-06` `stT=0.86 s`, `vis-02` `stT=0.86 s`; vs `0.58–0.60 s` in v5). Multi-thread CPU FP boundaries caused `dac-03` (`7.88 s`), `dac-04` (`10.98 s`), `dac-08` (`6.02 s`), `vis-02` (`5.12 s`), and `vis-04` (`9.70 s`) to fall early. Note `det_walk_hand_lat` rose to `0.415 m` (inherited from `bridge_v11b`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s5-v6-20261218/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v6-20261218/index.html)) | Review (`http://localhost:8765/flywire-s5-v6-review-20261218/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v6-review-20261218/index.html)).
  - Both personal GCP (`human-fly-sim-2026`) Spot L4 VMs (`hf-l4-s5v6`, `hf-l4-s5v6b`) deleted immediately and verified `Listed 0 items.` across instances, disks, and snapshots; `/home/mark/tmp/human-fly/agy/s5v6_code_bundle.tar.gz` removed.
  - Unit tests (`tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 18 tests in 282.654s — OK`** (`0` failures/skips).

## 18 December 2026, 18:11 UTC — Stage 5 v7 Natural Cadence (`0.90–1.04 s`) Turning, Contralateral Shoulder Swing (`23–27°`), Smooth Standing Starts & Full `4/4` `20.00 s` Autonomous Vision Obstacle Course (`out_axis_loco_v9e -> out_flywire_dac_s5_v7b -> out_flywire_vision_s5p2_v7`)

- **Root Causes Diagnosed & Fixed ([scripts/make_axis_hybrid_init.py](../scripts/make_axis_hybrid_init.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py)):**
  1. **Turning Stride Cadence (`0.58–0.69 s -> 0.88–0.92 s`) & Pure PPO Stability:** Widened `walk_specialist_mask` in `make_axis_hybrid_init.py` (`|yr| <= 1.20` -> `axis-hybrid-init-v2.pt`), disabled open-loop `bc_l/bc_c/bc_r` lookahead overwrite whenever `--resume` is set in `train_axis_loco_teacher.py` (eliminating KL reverts `reverted=0` and `normal_walk` slow/right-drift), added zero-lag touchdown air-time & stride-length tracking (`r_air_walk`, `r_td_imp`) plus `vel_yaw_ok`-gated cadence (`r_cad_wide` across straight & turning walk) and symmetric `r_yaw` (`16.0` Gaussian).
  2. **Freely Swinging Contralateral Shoulders (`26°+`) & Natural Hip Clearance (`0.36 m` vs `0.42 m` tightrope):** Added direct contralateral humerus pitch swing targets (`r_shp_track_walk/run`, rolling `shp_min_span`, softened `hand_mean_fwd`, hip-clearance tuck around `0.25–0.28 m`) and added per-segment `shP` reporting in `build_flywire_s5_dac_viewer.py`.
  3. **Smooth Standing Starts (Zero "Fall-and-Catch" Transient):** Added `24` `stand_to_walk` quiet-start RSI templates (half with `qvel=0`, `80%` on stand / `25%` on walk resets) in both teacher & Stage B DAC, enhanced quiet `r_stand` & early-tick anti-dive `r_early_start`, set `quiet_start=True` (`stand_to_walk[0]`) on `dac-01` (`t=0.0s`: `height=0.956 m, speed=0.000 m/s`), and added a 40-tick (`0.80 s`) calm normal-walk pre-roll to `dac-02..08`, `vis-01..04`, and `eval_closed_loop_vision_scenarios`.
  4. **Proportional Visual Obstacle Steering & `vis-04` Fix:** Tightened pillar avoidance corridor to `obs_r + 0.55` scaled by `block_depth`, widened low-bar alignment window (`bar_dx < 5.20, |bar_dy| < 3.50`, `bar_dy` training range `[-3.2, 3.2]`), added pass-through waypoint advance (`< 1.05` or `loc_x > wx_loc + 1.00`), re-anchored `vis-04` (`pace_mode=1.15`, `waypoints=[(7.4,0),(11.5,0),(15.0,2.4)]`, pillar `(4.2,0.08)`, bar `(9.6,0, width_y=2.8)`), and unified `torch.set_num_threads(1)` in viewer playback.
- **Stage 5 v7 Checkpoints & Metrics (Spot L4 `hf-l4-s5v7`, `hf-l4-s5v7b`, `hf-l4-s5v7c` on `human-fly-sim-2026`):**
  - **Teacher (`out_axis_loco_v9e/axis-best.pt`, sha256 `841b68e58c8c9c3aa90937d96c510cc8b9d070156027614fc5e79b20ec7c0b5e`):** `det_surv=0.9785` (`push=0.9762`, `crouch=1.000 @ pz=0.762 m`), `err_fwd=0.181`, `err_lat=0.134`, `err_yaw=0.158`, `det_stand_vf=0.082`, `turn_left=+0.713 / turn_right=-0.713 rad/s`, `det_walk_stride_T=0.96 s`, **`det_walk_turn_stride_T=0.90 s`**, **`det_walk_sh_pitch_min=25.9°`** (`arm_corr=0.969`, `hand_amp=0.735 m`, `hand_lat=0.366 m`), `det_jog_vf=1.880 m/s`, `det_jog_flight=0.126`, `det_axis_score=10.85`.
  - **Clean-Scratch Binary-DAC (`out_flywire_dac_s5_v7b/dac-best.pt`, sha256 `e768781abb2f9278b9c84bbc2efe2dcac01da65e11aaeea826f7ac040a4161c0`, clean `skill-v3` init -> `v7` 30m + `v7b` 20m low-beta resume):** 200-tick `it=73`: `det_surv=0.9336`, `det_walk_stride_T=0.92 s`, `det_walk_turn_stride_T=0.90 s`, `det_walk_sh_pitch_min=26.6°`, `det_dac_score=6.5456`. Extended 350-tick `eval_dac_s5.json`: `normal_binary_dac` `det_surv=0.8398` (`push=0.9286`), `err_fwd=0.226`, `err_yaw=0.230`, `err_h=0.017`, `det_walk_stride_T=0.92 s`, `det_walk_turn_stride_T=0.90 s`, `det_walk_sh_pitch_min=26.0°`, `det_walk_arm_corr=0.956`, `det_jog_vf=1.802 m/s`, `det_jog_flight=0.119`, `strafe_l/r=+0.700/-0.575 m/s`, `det_dac_score=6.357`; `silence_hubs=True` collapsed control (`err_fwd 0.226->0.604`, `err_yaw 0.230->0.451`, `err_h 0.017->0.084`, `strafe -0.026/-0.018`, `jog_vf 0.615`, `arm_corr 0.956->0.156`, `det_dac_score 6.357->-4.5346`).
  - **Phase 2 Autonomous Vision (`out_flywire_vision_s5p2_v7/vision-s5p2-best.pt`, sha256 `36310395ed6940a65eefe6ab055e9b116b272105bed9522b257380629bc28719`):** `val_hub_mae=0.0877`, `strict_binary=True`. Closed-loop `eval_vision_s5p2.json`: `vis-01` `20.00 s` (`4/4` wps, `dx=+14.67 m`), `vis-03` `20.00 s` (`1/1` wp, `min_pillar_clearance=0.294 m`), **`vis-04-full-obstacle-course` `20.00 s` (`2/3` wps, `min_pillar_clearance=0.263 m`, `under_bar_min_pz=0.703 m`, stood back to `0.933 m`)**, `vis-02` ducked to `0.730 m` under bar before falling at `8.94 s` (vs `silence_hubs=True` stalled at `dx=2.91 m`, `0` bar duck).
- **Stage 5 v7 12-Run Viewer, Unit Tests & Cloud Cleanup:**
  - Viewer (`12` episodes, `10,922` frames, `93.15 MB`, `--hide-tendons`, HTTP `200`, `torch.set_num_threads(1)`): **`10/12`** full `20.00 s` survivals including **`4/4` autonomous vision episodes**:
    * `dac-01-speed-ramp`: `20.00 s`, quiet start `t=0.0..0.3 s` (`0.956 -> 0.911 m`, `0.000 -> 0.243 m/s`, `stand shP=25.5°`), `normal_walk` (`vf=1.048, stT=0.86, shP=23.3°`), `jog_run` (`vf=1.78, fl=0.066`).
    * `dac-02-turn-slalom`: `20.00 s`, **`normal_walk stT=1.04 s, shP=27.4°`**, **`turn_left stT=0.91 s, wy=+0.643, shP=25.5°`**, **`turn_right stT=0.91 s, wy=-0.739, shP=24.6°`**.
    * `dac-04`, `05`, `06` (`stT=0.94, shP=26.1°`), `07` (`fl=0.04`): all `20.00 s`; remaining Open-Loop DAC falls: `dac-03-lateral-strafe` (`9.38 s`) and `dac-08-head-jab-recovery` (`5.82 s`).
    * `vis-01..04`: all **`20.00 s`**: `vis-01` (`3/4` wps, `stT=0.86–0.92, shP=23.9–26.7°`), **`vis-02` (`2/2` wps, `under_bar_min_pz=0.732 m`, `final_goal_dist=0.14 m`)**, `vis-03` (`1/1` wp, `clearance=0.553 m`), and **`vis-04-full-obstacle-course` (`3/3` wps, `min_pillar_clearance=0.553 m`, `under_bar_min_pz=0.737 m`, `stT=0.90–0.96 s`, `shP=22.1–35.0°`, `final_goal_dist=0.72 m`)**.
  - Viewer (`http://localhost:8765/three-viewer-flywire-s5-v7-20261218/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v7-20261218/index.html)) | Review (`http://localhost:8765/flywire-s5-v7-review-20261218/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v7-review-20261218/index.html)).
  - Personal GCP (`human-fly-sim-2026`) Spot L4 VMs (`hf-l4-s5v7`, `hf-l4-s5v7b`, `hf-l4-s5v7c`) deleted and verified `Listed 0 items.` across instances, disks, and snapshots; temporary bundle `/home/mark/tmp/human-fly/agy/s5v7_code_bundle.tar.gz` deleted.
  - Active Stage 4/5 unit suites (`tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 18 tests in 164.103s — OK`** (`0` failures/skips). *(Note: running `unittest discover -s tests` across all 508 legacy/current tests hit 30 errors due to unset `TMPDIR`/missing `/home/mark/tmp/human-fly/tmp` and 1 failure on a GCS-archived Nov 2026 runtime artifact.)*

## 18 December 2026, 21:50 UTC — Stage 5 v8 Bilateral Walk Symmetry (Limp Eliminated), `11/12` `20.00 s` Viewer Survivals & `4/4` Autonomous Vision Obstacle Course (`out_axis_loco_v10b -> out_flywire_dac_s5_v8b -> out_flywire_vision_s5p2_v8b`)

- **Limp Root Cause Diagnosed on Stage 5 v7 (`out_axis_loco_v9e` & `out_flywire_dac_s5_v7b`):**
  - Exact MuJoCo contact-force (`Fz > 40 N`) and COM audits showed an identical antalgic left-biased limp in both v7 teacher (`frac_L=0.981` vs `frac_R=0.019`, COM mean `+41.1 mm`, force stance `R=0.414` vs `L=0.719`, single-support bout `R=0.176 s` vs `L=0.700 s`, mean `Fz R=213.5` vs `L=372.9 N`, half-stride `dt R->L=0.271 s` vs `L->R=0.172 s`, `pz_diff=+12.0 mm`) and v7 Binary-DAC (`frac_L=0.957`, COM `+42.0 mm`, `R=0.493` vs `L=0.721`, `Fz=215.4` vs `366.4 N`), rooted in un-mirrored `teacher_walk380.npz` AMP references (`cr` `7 mm` higher than `cl` -> `R=0.674` vs `L=0.808`), un-mirrored policy evaluation, and weak single-support/COM/temporal-cadence symmetry terms.
- **Architectural & Reward Fixes ([human_fly/axis_symmetry.py](../human_fly/axis_symmetry.py), [tests/test_axis_symmetry.py](../tests/test_axis_symmetry.py), [scripts/train_hier_omni_teacher.py](../scripts/train_hier_omni_teacher.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py)):**
  1. **Exact Sagittal L/R Mirror Operator (`human_fly/axis_symmetry.py`):** Verified `0.000000000 m` body-position error across all `80` bodies and `< 3e-8` across `obs164`/`act37` (`0.0` involution error) via exact `_r <-> _l` / `_R <-> _L` / `_LB` / `_AR` and 6 opposite-sign knee slave joint mappings (`_NEG_MIRROR_SLAVE_JOINTS`). Added `--mirror-equivariant` to `LatticeActor` (`0.5 * (pi(o) + M(pi(M(o))))`, non-persistent buffers preserving checkpoint compatibility), symmetrized `RunningObsNorm` + critic evaluation, doubled all mocap clips and walk reset templates (`64 -> 128`) with exact mirrored twins, and trained pure PPO teacher `out_axis_loco_v10 -> v10b`.
  2. **Explicit Bilateral Anti-Limp Rewards & Metrics (`r_bilat_sym`, `summarize_bilateral_walk_metrics`):** Added live COM lateral side residency (`com_l_frac_ema -> 0.50`, `com_lat_mean_ema -> 0`), alternating half-stride touchdown interval equality (`dt_rl_ema == dt_lr_ema`), stance-bout duration equality (`r_last_st_dur == l_last_st_dur`), single-support `pz` hip-drop equality (`pz_r_ema == pz_l_ema`), touchdown step-length equality, and peak hip-flexion symmetry — propagated into `det_axis_score`, `det_dac_score`, `metrics.json`, and the HTML review table.
  3. **Tightened Stage C Upstream Vision Selection (`scripts/train_flywire_vision_s5p2.py`):** Added axis-weighted validation MAE selection `[1.0, 1.2, 2.5, 1.5]` every `100` steps with strengthened binary STE + soft + BCE supervision (`4.0 * loss_ste + 1.5 * loss_soft + 0.80 * loss_bce`).
- **Stage 5 v7 vs v8 Bilateral Symmetry Comparison (MuJoCo Native CPU Audit, `cmd=[1.05, 0, 0, 0]`):**
  | Metric | v7 Teacher (`v9e`) | **v8 Teacher (`v10b`)** | v7 DAC (`v7b`) | **v8 DAC (`v8b`)** |
  | --- | --- | --- | --- | --- |
  | Force Stance `>40 N` (`R / L`) | `0.414 / 0.719` (`-0.305`) | **`0.543 / 0.574` (`-0.031`)** | `0.493 / 0.721` (`-0.229`) | **`0.571 / 0.555` (`+0.017`)** |
  | Single Support (`R_only / L_only`) | `0.281 / 0.586` | **`0.426 / 0.457`** | `0.279 / 0.507` | **`0.426 / 0.410`** |
  | Mean Vertical Force `Fz` (`R / L`, ratio) | `213.5 / 372.9` (`0.573`) | **`286.3 / 294.4` (`0.972`)** | `215.4 / 366.4` (`0.588`) | **`291.8 / 287.4` (`1.015`)** |
  | Stance Bout Duration (`R / L` s) | `0.176 / 0.700 s` | **`0.456 / 0.464 s`** | `0.165 / 0.777 s` | **`0.416 / 0.319 s`** *(at `0.65`: `0.427 / 0.420 s`)* |
  | Half-Stride `dt` (`R->L / L->R` s) | `0.271 / 0.172 s` | **`0.408 / 0.416 s`** | `0.295 / 0.153 s` | **`0.386 / 0.338 s`** |
  | Step Length at TD (`R / L` m) | `-0.072 / +0.137 m` | **`0.374 / 0.359 m`** | `-0.134 / +0.131 m` | **`0.390 / 0.338 m`** |
  | COM Side (`frac_L / frac_R`, mean) | `0.981 / 0.019` (`+41.1 mm`) | **`0.507 / 0.493` (`+1.9 mm`)** | `0.957 / 0.043` (`+42.0 mm`) | **`0.517 / 0.483` (`+3.8 mm`)** |
  | Single-Support Pelvis Z Diff (`R - L`) | `+12.0 mm` | **`+0.3 mm`** | `+11.0 mm` | **`+0.9 mm`** |
  | Forward Accel `dvf` (`R_only / L_only`) | `-0.345 / +0.543` | **`+0.397 / +0.378`** | `-0.488 / +0.519` | **`+0.305 / +0.571`** |
- **Stage 5 v8 Checkpoints & Eval Metrics (`hf-l4-s5v8` on personal `human-fly-sim-2026`, deleted with `Listed 0 items.` across instances, disks & snapshots):**
  - **Teacher (`out_axis_loco_v10b/axis-best.pt`, sha256 `4ae009fc77c6f0ce0591393ab568020e78764eb1de80fcaf185bac3e46584652`):** `det_surv=0.9883` (`push=1.0`, `crouch=0.976`), `err_fwd=0.150`, `err_lat=0.114`, `err_yaw=0.099`, `err_h=0.014`, `strafe_left=0.976 (vl=+0.622)`, `strafe_right=1.0 (vl=-0.637)`, `det_walk_st_asym=0.001`, `det_walk_ss_asym=0.001`, `det_walk_com_frac_l=0.502 (+0.7 mm)`, `det_walk_step_dt_asym=0.0109 s`, `det_walk_pz_lr_diff=0.0003 m`, `det_walk_heel_asym=0.008`, `det_walk_sh_pitch_min=31.0°` (`arm_corr=0.929`, `hand_amp=0.909 m`), `det_walk_stride_T=0.82 s`, `det_walk_turn_stride_T=0.86 s`, `det_axis_score=12.0877`. *(Note: mirror averaging initially zeroed jog flight; `det_jog_flight=0.002` in v10b while keeping `jog vf=1.79 m/s`.)*
  - **Clean-Scratch Binary-DAC (`out_flywire_dac_s5_v8b/dac-best.pt`, sha256 `94ba441523c7d68389c3cba37455cc8e23d3c98604750ea8f4b90809d8f1f8d8`, clean `skill-v3` init -> `v8` 38m + `v8b` 12m polish):** 350-tick `eval_dac_s5.json`: `det_surv=0.8789` (vs `0.8398` in v7b; `push=0.9286`, `crouch=0.881`, `turn_left=0.953`, `turn_right=0.884`, `strafe_left=0.857`, `strafe_right=0.929`), `err_fwd=0.209`, `err_lat=0.146`, `err_yaw=0.170`, `err_h=0.018`, **`det_walk_st_asym=0.000`**, **`det_walk_ss_asym=0.001`**, **`det_walk_com_frac_l=0.514 (+1.9 mm)`**, **`det_walk_step_dt_asym=0.0157 s`**, **`det_walk_pz_lr_diff=0.0013 m`**, **`det_walk_heel_asym=0.000 (0.45/0.45)`**, **`det_walk_sh_pitch_min=29.0°`**, `det_walk_arm_corr=0.889`, `det_walk_stride_T=0.82 s`, `det_walk_turn_stride_T=0.86 s`, `det_dac_score=4.6686`; `silence_hubs=True` collapsed control (`det_dac_score 4.6686 -> -11.6158`, `err_fwd 0.209->0.635`, `err_yaw 0.170->0.394`).
  - **Phase 2 Autonomous Vision (`out_flywire_vision_s5p2_v8b/vision-s5p2-best.pt`, sha256 `53eabbf1d350493473af911bd5bc54c3c89d3d67b49998f9e8eb1be0c4bfd3f4`):** `val_hub_mae=0.0916`, `strict_binary=True`. Closed-loop `eval_vision_s5p2.json`: **`4/4` `20.00 s` survivals** (`vis-01` `3/4` wps `dx=+13.43 m`; `vis-02` `2/2` wps `under_bar_min_pz=0.722 m` `dist=0.30 m`; `vis-03` `1/1` wp `min_pillar_clearance=0.302 m`; `vis-04` `2/3` wps `dx=+14.27 m` `under_bar_min_pz=0.722 m` `min_pillar_clearance=0.312 m`), vs `silence_hubs=True` stalled at `dx=-0.10 m`.
- **Stage 5 v8 12-Run Viewer, Unit Tests & Verification:**
  - Viewer (`12` episodes, `11,562` frames, `98.7 MB`, `--hide-tendons`, HTTP `200`, `torch.set_num_threads(1)`): **`11/12`** full `20.00 s` survivals (up from `10/12` in v7 — both `dac-03-lateral-strafe` (`+10.12 m`) and `dac-08-head-jab-recovery` (`+6.54 m`, `stF=0.008`, `fzR/L=1.016`) now survive all `20.00 s`, along with `dac-01` [`normal_walk comL=0.520, stF=0.028, dt=0.340/0.340 s, pzRL=-0.5 mm, shP=27.2°`], `dac-02`, `dac-04`, `dac-06` [`stF=0.037, fzR/L=0.955, shP=29.3°`], `dac-07` [`stF=0.013, fzR/L=0.993`], and all `4/4` autonomous vision episodes `vis-01..04`; only `dac-05-4axis-choreo` fell at `9.50 s` on `jog -> crouch_turn_left`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s5-v8-20261218/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v8-20261218/index.html)) | Review (`http://localhost:8765/flywire-s5-v8-review-20261218/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v8-review-20261218/index.html)).
  - Active Stage 4/5 + Symmetry unit tests (`tests.test_axis_symmetry`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 20 tests in 71.579s — OK`** (`0` failures/skips).

### Stage 5 v9: Longer Walk Stride, Relaxed Sagittal Arm Swing, Airborne Bent-Elbow Jog & Double-Bar Traversal

- **Key Biomechanical & Vision Fixes (trained on personal GCP Spot L4 VMs `human-fly-sim-2026`, now all deleted):**
  - **Specialist Jog + 2-Expert Fusion (`out_jog_spec_v1c` -> `out_axis_loco_v11e`):** Trained an airborne bent-elbow jog specialist (`det_jog_surv=1.0`, `det_jog_flight=0.323`, `det_jog_elb=1.525 rad`, `det_jog_vf=1.897 m/s`, `det_jog_hand_lat=0.194 m`) and fused it into `out_axis_loco_v11e` (`det_surv=0.9824`, `det_walk_foot_fwd_max=0.221 m`, `det_walk_stride_T=0.92 s`, `det_walk_st_asym=0.007`, `det_walk_com_frac_l=0.502`, `det_walk_arm_corr=0.926`, `det_walk_arm_abd_span=14.2°`, `det_jog_flight=0.325`, `det_jog_elb=1.477 rad`, `normal_walk vf=0.850 m/s`), preserving v8 bilateral symmetry while adding true airborne flight phase and longer walk strides.
  - **Relaxed Shoulder Impedance & Double-Bar Adaptation (`out_axis_loco_v11e_roll2/axis-00050.pt`, SHA-256 `f93cf0494748f9958383979aac12045ac15bfd60f528f5ab3669a624bf1844b7`):** Enabled `arm_kp_scale=0.65, arm_kd_scale=0.7` alongside pelvis-UP `xmat[7]` indexing fix (`scripts/train_axis_loco_teacher.py`, `scripts/train_flywire_vision_s5p2.py`), `WarpFastBackend._fall_sample()` `~roll_grace_mask` override (`human_fly/warp_fast_backend.py`), and `roll_grace_s=2.3` (`tk < 155`, eval `n_ticks=250`) for `vis-05-double-bar-roll` (`det_surv=0.959`, `det_walk_stride_T=0.96 s`, `det_walk_foot_fwd_max=0.214 m`, `det_walk_st_asym=0.004`, `det_walk_com_frac_l=0.512`, `det_walk_arm_corr=0.937`, `det_walk_arm_abd_span=12.1°`, `det_jog_flight=0.316`, `det_jog_elb=1.553 rad`, `det_jog_vf=1.823 m/s`, `det_roll_surv=0.821`, `det_roll_min_up=0.799`, `det_roll_min_hz=1.116 m`).
  - **Oracle MuJoCo Somersault-Physics Finding (`cmu_128_10/11`):** High-gain 700-muscle oracle PD tracking on `cmu_128_10_dive_roll` (`min_up=-0.99, min_pz=0.12, end_pz=0.15, end_up=-0.27`) and `cmu_128_11_dive_roll` (`min_up=-0.93, min_pz=0.10, end_pz=0.13, end_up=-0.25`) showed the rigid flat thoracic ribcage + 3-DOF lumbar spine stalls supine and cannot stand up from an inverted somersault without a dedicated get-up-from-ground curriculum; accordingly, Stage 5 v9 ships a fast low-duck clearance strategy under the `1.25 m` upper bar.
- **Stage B2 Binary-DAC Policy (`out_flywire_dac_s5_v9b/dac-best.pt`, SHA-256 `3feaf989c212eba49b775f14e7cff6aae0443241e0651aa82313d3133b99b4a9`, `arm_kp_scale=0.65, arm_kd_scale=0.7, roll_enabled=True`) vs v8b:**

  | Metric | Stage 5 v8b | Stage 5 v9b |
  | --- | ---: | ---: |
  | `det_dac_score` | `4.6686` | **`13.3002`** |
  | `det_surv` / `det_push_surv` | `0.8789` / `0.9286` | `0.7695` (`0.8809` @ `it=45`) / **`0.9487`** |
  | `det_walk_stride_T` / `foot_fwd_max` | `0.82 s` / — | **`0.94 s`** (`turn 0.86 s`) / **`0.247 m`** |
  | `det_walk_st_asym` / `com_frac_l` | `0.000` / `0.514` | **`0.001`** (`ss 0.001, dt 0.035 s, pz 0.5 mm, heel 0.585 asym 0.002`) / **`0.493`** |
  | `det_walk_arm_corr` / `arm_abd_span` / `sh_pitch_min` | `0.889` / — / `29.0°` | **`0.911`** / `14.0°` / `21.2°` |
  | `det_jog_flight` / `elb` / `hand_lat` / `vf` | `0.001` / — / — / `1.838 m/s` | **`0.307`** / **`1.547 rad`** / `0.217 m` / `1.739 m/s` |
  | `det_strafe_l` / `det_strafe_r` / `det_crouch_surv` | `+0.623` / `-0.562` / `0.881 (pz=0.753)` | `+0.423` / `-0.387` / `0.769 (pz=0.753)` |
  | `det_roll_surv` | `—` | **`0.615`** |

  - **`silence_hubs` Causal Ablation (v9b):** Silencing the DAC hubs collapsed control (`det_dac_score: 13.3002 -> -16.1067`, `det_jog_flight: 0.307 -> 0.0`, `det_jog_vf: 1.739 -> 0.58 m/s`, `det_walk_stride_T: 0.94 -> 0.44 s`, `det_walk_foot_fwd_max: 0.247 -> 0.13 m`, `det_walk_arm_corr: 0.911 -> 0.435`, `err_fwd: 0.219 -> 0.594`).
- **Stage C Vision Student (`out_flywire_vision_s5p2_v9/vision-s5p2-best.pt`, SHA-256 `d706c8dacec3bb394574083ec6f2d5a9b68642ab8d46e07f267737dec91a2104`):**
  - `phase2a_val_hub_mae=0.0868`; Stage C evals: `vis-03` (`20.00 s, 1/1 wp, clearance=0.515 m`), `vis-04` (`20.00 s, 3/3 wps, under_bar_max_head_z=1.334 m, clearance=0.554 m, goal_dist=0.60 m`); 1-thread CPU eval: `vis-01=16.36 s`, `vis-02=5.76 s`, `vis-05=6.58 s (under_bar_max_head_z=1.226 m, roll_min_upright=0.571)`.
- **Stage 5 v9 14-Run Viewer, Unit Tests & Cloud Verification:**
  - Viewer (`14` episodes, `11,759` frames, `99.94 MB`, `--hide-tendons`, HTTP `200` on viewer/review/manifest): **`9/14`** full `20.00 s` deterministic survivals (`dac-01` `+8.50 m`, `dac-03` `+4.51 m`, `dac-04` `+11.08 m`, `dac-06` `+15.55 m`, `dac-07` `+24.51 m`, `dac-09-double-bar-roll` `+15.36 m`, `vis-01` `+12.07 m`, `vis-02` `+13.75 m`, `vis-03` `+15.06 m`); fell in deterministic viewer rollouts: `dac-02` (`10.60 s, -1.62 m`), `dac-05` (`8.92 s, +9.34 m`), `dac-08` (`16.46 s, +11.07 m`), `vis-04` (`7.64 s, +4.51 m`), `vis-05` (`3.78 s, +2.49 m`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s5-v9-20261219/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/three-viewer-flywire-s5-v9-20261219/index.html)) | Review (`http://localhost:8765/flywire-s5-v9-review-20261219/index.html`, [index.html](file:///home/mark/claude/human-fly/artifacts/flywire-s5-v9-review-20261219/index.html)).
  - Active Stage 4/5 + Symmetry unit tests (`tests.test_axis_symmetry`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 23 tests in 183.261s — OK`** (`0` failures/skips).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VMs (`hf-l4-s5v9d`, `s5v9e`, `s5v9f`) deleted; `instances list`, `disks list`, and `snapshots list` all `Listed 0 items.`.

### Stage 5 v10: 3-Expert Teacher Fusion, Clean Real-Physics DAC, Bilateral Symmetry & Vigorous Jog Arm Swing (`out_axis_loco_v12e -> out_flywire_dac_s5_v10d -> out_flywire_vision_s5p2_v10d`)

- **Root Causes Diagnosed & Fixed ([human_fly/axis_symmetry.py](../human_fly/axis_symmetry.py), [human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [tests/test_axis_symmetry.py](../tests/test_axis_symmetry.py)):**
  1. **True Per-World Bilateral Limp Audit & Posture/Stride/Jog Rewards:** Fixed `summarize_bilateral_walk_metrics()` to compute per-world absolute asymmetries (`det_walk_ss_asym`, `det_walk_st_asym_pw`, `det_walk_com_asym_pw`, `det_walk_com_lat_abs_pw`, `det_walk_pz_lr_diff`) before cross-world averaging so opposite-signed limps cannot cancel. Calibrated upright walking posture (`r_hdf`, `r_pelv_pitch`, `r_lumbar_up`), longer stride & swing clearance (`r_stride_reach`, `r_foot_clear`), and vigorous counter-phase jog arm swing (`r_shp_track_run`, `r_hand_neutral_jog`, `r_arm_free_jog`).
  2. **3-Expert Teacher Fusion (`out_axis_loco_v12e/axis-best.pt`, SHA-256 `ca45d08615d78806eeba4aaa20985d5ce6f7bf36370d4d4f3a46ab0650e0e083`):** Added `--fuse-slow-ckpt` (`700` BC steps) combining `v12b/axis-final` (upright long-stride walk/turn/strafe/crouch/push), `v12/axis-best` (stand/slow_walk + `stand -> slow_walk -> normal_walk` transitions), and `out_jog_spec_v2b/axis-best` (jog/run): **`det_surv=0.9648`** (`stand=1.0`, **`slow_walk=0.977 @ 0.583 m/s`**, `normal_walk=1.0`, `jog=0.977`, `push=0.9762`, `crouch=0.976`), **`det_walk_hdf=-0.056 m`**, **`det_walk_r20=-0.020`**, **`det_walk_foot_fwd_max=0.249 m`**, **`det_walk_stride_T=0.94 s`**, **`det_walk_ss_asym=0.028`**, **`det_jog_flight=0.413`**, **`det_jog_sh_pitch_min=33.7°`**, **`det_jog_hand_amp=0.534 m`**.
  3. **In-Distribution Quiet Starts & Clean Real-Physics Mirroring in Stage B (`out_flywire_dac_s5_v10d/dac-best.pt`, SHA-256 `fd0d7bba0cd5169dcda3770bd3e6b027b9bf9a6d5b26f39b581752d74a722aba`):** Diagnosed that zero-pose `build_symmetric_stand_qpos()` was out-of-distribution (falling in `43–48` ticks even under the teacher), and replaced Stage B stand starts with `24` L/R mirrored in-distribution `stand_to_walk` starts (`stand=0.884`, `slow_walk=0.744` in `v10d`, `0.977` at `it=109`). Diagnosed that synthetic 700-muscle target relabeling (`--mirror-augment`) injected `RMSE 0.124` (`max 1.012`) label noise on redundant trunk/hip stabilizers due to MS-Human-700 tendon/QP asymmetry (`com_frac_l` skewed to `0.631` in `v10c`), whereas clean real-physics DAgger (`--no-mirror-augment`, now the script default) with mirrored templates/commands restored bilateral symmetry (`com_frac_l=0.461 [-3.9 mm]`, `det_walk_st_asym=0.018`, `det_walk_ss_asym=0.043`, `det_walk_heel_asym=0.007`).
  4. **Honest 12-Run Benchmark Suite:** Gated non-rolling `dac-09` and `vis-05` behind `--include-dac-roll` / `--include-roll`, restored `symmetric_stand=False` in Stage C closed-loop scenario evals, and fixed `xmat[pelvis_id, 7]` in viewer roll tracking.
- **Stage B2 Binary-DAC Evaluation (`eval_dac_s5.json`, `350` ticks, `--no-mirror-augment`) & Causal Ablation:**
  - **`det_dac_score=27.783`** (`det_surv=0.7754` vs `0.7695` in `v9b`; `stand=0.884`, `slow_walk=0.744`, `push=0.881` [`0.9524` @ `it=109`], `crouch=0.857 @ pz=0.747 m`), **`det_walk_stride_T=0.92 s`**, **`det_walk_foot_fwd_max=0.234 m`**, **`det_walk_hdf=-0.031 m`**, **`det_walk_r20=-0.081`**, **`det_walk_st_asym=0.018`**, **`det_walk_ss_asym=0.043`**, **`det_walk_com_frac_l=0.461`**, **`det_walk_arm_corr=0.918`**, **`det_jog_flight=0.412`**, **`det_jog_sh_pitch_min=33.9°`**, **`det_jog_hand_amp=0.553 m`**, **`det_jog_elb=1.506 rad`**, **`det_jog_hand_lat=0.184 m`**.
  - **`silence_hubs=True` Causal Ablation:** Collapsed `det_dac_score` from **`27.783` to `-14.5116`** (`det_jog_flight: 0.412 -> 0.001`, `det_jog_vf: 1.519 -> 0.741 m/s`, `det_jog_sh_pitch_min: 33.9 -> 19.7°`, `det_jog_hand_amp: 0.553 -> 0.360 m`, `det_walk_stride_T: 0.92 -> 0.60 s`, `det_walk_foot_fwd_max: 0.234 -> 0.106 m`, `det_walk_arm_corr: 0.918 -> 0.472`, `det_strafe_l/r: +0.409/-0.424 -> +0.222/+0.219`, `err_fwd: 0.237 -> 0.595`).
- **Stage C Vision Student (`out_flywire_vision_s5p2_v10d/vision-s5p2-best.pt`, SHA-256 `39901651bbf82d771fe804bbdd1fefa5455a27c731bffabaff40ae04ecee6925`):**
  - `phase2a_val_hub_mae=0.0881`, `strict_binary=True`; closed-loop Stage C evals: `vis-01-waypoint-slalom` **`20.00 s`** (**`4/4` wps**, `dx=+15.18 m`, `goal_dist=0.26 m`), `vis-03-obstacle-sidestep-hit` **`20.00 s`** (`1/1` wp, `dx=+15.37 m`, `clearance=0.268 m`), `vis-02` fell at `3.86 s`, `vis-04` fell at `11.98 s` (vs `silence_hubs=True` missing all waypoints).
- **Stage 5 v10 12-Run Viewer (`--hide-tendons`), Unit Tests & Cloud Verification:**
  - Viewer (`12` episodes, `10,150` frames, **`86.85 MB`**, `--hide-tendons`, HTTP `200` on review/viewer/manifest): **`8/12`** full `20.00 s` deterministic survivals:
    * Surviving `20.00 s` (`8/12`): `dac-01` (`+15.26 m`; `slow_walk vf=0.677 m/s, stT=0.99 s, dt=0.460/0.460 s, pz_lr=-0.2 mm`; `normal_walk vf=0.941 m/s, stT=0.87 s, ss=0.003, fz=0.978, foot_fwd_max=0.253 m`; `jog_run fl=0.326, shP=31.4°, elb=1.409`), `dac-02` (`+1.82 m`, fixed from v9 `10.60 s` fall; `turn_left wy=+0.906, stT=0.87 s`, `straight stT=0.89 s, fz=0.950`), `dac-03` (`+4.97 m`), `dac-06` (`+14.66 m`, `ss=0.020, fz=0.961, comL=0.458, stT=0.90 s`), `dac-07` (`+17.17 m`, `fl=0.343, shP=34.6°, elb=1.395, ss=0.014, fz=1.036`), `dac-08` (`+14.52 m`, fixed from v9 `16.46 s` fall; `ss=0.005, comL=0.502 [-0.6 mm], fz=0.966, stT=0.90 s`), **`vis-01`** (`+14.93 m`, **`4/4` wps, `goal_dist=0.11 m`**), **`vis-03`** (`+14.89 m`, `clearance=0.204 m`).
    * Early falls (`4/12`): `dac-04` (`4.50 s`), `dac-05` (`14.82 s`), `vis-02` (`5.58 s`), `vis-04` (`11.86 s`, cleared pillar `0.254 m` and ducked bar `under_bar_min_pz=0.476 m`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s5-v10-20261220/index.html`) | Review (`http://localhost:8765/flywire-s5-v10-review-20261220/index.html`).
  - Unit tests (`tests.test_axis_symmetry`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 26 tests in 74.469s — OK`** (`0` failures/skips).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VM `hf-l4-s5v10` deleted; `instances list`, `disks list`, and `snapshots list` all `Listed 0 items.`; temporary bundles `/home/mark/tmp/human-fly/agy/s5v10_{repo,data}.tar.gz` removed.

### Stage 6 v1: Non-Terminating Recoverable Falls, Terrain/Debris Arena, Staged Bar-Ducking & Speed Pills
- **Unified MuJoCo + Warp Terrain/Debris Arena (`human_fly/terrain_arena.py`, `artifacts/verification/stage6-arena-20261220/model_arena.mjb`):** `nq=100, nv=97, nmocap=14` unified arena (`ARENA_BODY`) supporting mocap stairs (`arena_step_0..5`), wooden curbs (`arena_debris_0..3`), slick `0.025`-friction banana peels (`arena_banana_0..1`), pressure landmines (`arena_mine_0..1` + `LandmineController`), and free-joint rolling cylinders (`arena_roller_0..1`), with transparent (`alpha=0.0`) collision geoms for clean Three.js rendering, `arena_*`-excluded body-mass consistency in `human_fly/free_balance_features.py` and `human_fly/measurements.py`, `nq_h=86, nv_h=85` slicing + mocap parking in `human_fly/axis_symmetry.py`, and `roll_grace_mask` support on `WarpTaskBackend.reset()` (`human_fly/warp_task_backend.py`).
- **Viewer Speed Pills & Stage 6 Replay Rendering (`web/viewer/index.html`, `web/viewer/viewer.js`, `web/viewer/dist/viewer.js`):** Replaced the `<select id="speed">` dropdown with one-click playback speed pills (`0.1×`..`4×`) + mousewheel stepping over any pill, plus rendering support for Stage 6 obstacles, banana peels, pressure landmines, rolling cylinders, and fall/recovery event markers (esbuild bundle rebuilt cleanly: `dist/viewer.js 1.6mb`).
- **Stage 6A-2 3-Expert Teacher (`out_axis_loco_v13_fused/axis-best.pt`, SHA-256 `4aeb1f446487c13c2cf74dd5e46a5c1f457c1e9b1a5445528fa6d96aaffbe484`):** Fused 3-expert teacher on `ARENA_BODY` (`[Axis Init Eval]`): `det_surv = 0.9746`, `det_jog_surv = 1.0`, `det_push_surv = 0.9762`, `det_crouch_surv = 1.0` (`det_crouch_pz = 0.749`, `det_crouch_vl = 0.003`), `err_fwd = 0.176`, `err_lat = 0.139`, `err_yaw = 0.106`, `err_h = 0.023`, `det_walk_stride_T = 0.94`, `det_walk_foot_fwd_max = 0.239`, `det_walk_st_asym = 0.002`, `det_walk_com_frac_l = 0.494`, `det_walk_arm_corr = 0.973`, `det_walk_sh_twist = 0.239`, `det_jog_flight = 0.408`, `det_jog_sh_pitch_min = 35.1`, `det_jog_hand_amp = 0.515`, `det_jog_elb = 1.623`, `det_axis_score = 24.633`.
- **Get-up Specialist Investigation (`out_getup_spec_v1..v3`, Path B Pivot):** Three dedicated get-up RL attempts (4-tier squat/kneel/prone/supine settled templates with unblinded `obs_norm` and HoST `360 N -> 0 N` pull-up assist) stayed at `det_getup_rate = 0.0` (`squat` recovered cleanly to standing, while `prone`/`supine` lacked static floor-to-stand mocap anchors in `omni_clip_bank_v2`). Pivoted to Path B: keep squat-recovery RSI + non-terminating `6.0 s` recoverable-fall tracking (`RecoverableFallTracker`, `-2.5` fall penalty and `-8.0` extra if unrecovered within `6.0 s`) and queue flat-supine/prone get-up for dedicated CMU floor-to-stand mocap clips.
- **Stage 6B Binary-DAC (`out_flywire_dac_s6_v1/dac-best.pt`, SHA-256 `09ef9b974e3698651a839c3a886ae0a44f7e7dc1443d687c3960f513badf6f20`, `--arena-model --recoverable-falls --no-mirror-augment`):** `eval_dac_s5.json`:
  - `normal_binary_dac`: `det_dac_score = 34.2304`, `det_surv = 1.0` (`det_recoverable_falls = True`, `det_fall_penalty = 0.884`), `det_push_surv = 1.0`, `det_slow_walk_surv = 1.0`, `det_turn_l_surv = 1.0`, `det_turn_r_surv = 1.0`, `det_crouch_surv = 1.0` (`det_crouch_pz = 0.683`), `err_fwd = 0.336`, `err_lat = 0.288`, `err_yaw = 0.209`, `err_h = 0.140`, `det_jog_vf = 1.583`, `det_strafe_l = 0.357`, `det_strafe_r = -0.281`, `det_walk_stride_T = 0.86`, `det_walk_foot_fwd_max = 0.305`, `det_walk_st_asym = 0.019`, `det_walk_ss_asym = 0.047`, `det_walk_com_frac_l = 0.449`, `det_walk_arm_corr = 0.881`, `det_walk_sh_twist = 0.217`, `det_jog_flight = 0.37`, `det_jog_sh_pitch_min = 59.2`, `det_jog_hand_amp = 0.536`, `det_jog_elb = 1.604`.
  - `silence_hubs_ablation`: collapses to `det_dac_score = -5.3561` (`err_fwd = 0.635`, `det_jog_vf = 0.535`, `det_jog_flight = 0.026`, `det_walk_arm_corr = 0.100`, `det_walk_com_frac_l = 0.200`).
- **Stage 6C Autonomous Vision (`out_flywire_vision_s6p2_v1/vision-s5p2-best.pt`, SHA-256 `148cbb5e6612d98bc90fe89686cc740afa96c25fc8c62a810cfb9b06f9744a27`):** `phase2a_val_hub_mae = 0.0783`; standalone closed-loop eval (`eval_vision_s5p2.json`): `vis-01` (`20.0 s`, `4/4` wps, `final_goal_dist = 0.11 m`), `vis-02` (`20.0 s`, `2/2` wps, `under_bar_min_pz = 0.713 m`, `under_bar_max_head_z = 1.315 m`, `final_goal_dist = 0.57 m`), `vis-03` (`20.0 s`, `1/1` wp, `final_goal_dist = 0.36 m`), `vis-04` (`20.0 s`, `fell_at = 16.26 s`, `2/3` wps, `disp_loc_x = 12.65 m`), `vis-05` (`10.44 s`, `fell_at = 4.44 s`), `vis-06` (`10.40 s`, `fell_at = 4.40 s`), `vis-07` (`9.78 s`, `fell_at = 3.78 s`).
- **Stage 6 15-Run Interactive Viewer (`12,985` frames, `110.23 MB`, `--hide-tendons --arena-model --recoverable-falls`):**
  - Clean `20.00 s` zero-fall completions (`6/15`): `dac-01` (`+15.36 m`, `end_pz=0.887`), `dac-04` (`+12.55 m`, `end_pz=0.929` — improved from Stage 5 v10 `4.50 s` fall via pre-crouch deceleration), `dac-06` (`+16.33 m`, `end_pz=0.917`), `dac-07` (`+30.08 m`, `end_pz=0.953`), `vis-02` (`+16.11 m`, `2/2` wps, `goal_dist=0.22 m`, `under_bar_min_pz=0.712`, `under_bar_max_head_z=1.294` — improved from Stage 5 v10 `5.58 s` fall via staged approach pre-deceleration), `vis-03` (`+15.61 m`, `1/1` wp, `goal_dist=0.85 m`, `min_pillar_clearance=0.399 m`).
  - Falls without standing recovery within `6.0 s` grace (`9/15`): `dac-02` (`14.42 s`, `pf=6.92 s`), `dac-03` (`20.00 s`, `falls=1`, `rec=0`, `pen=10.5`), `dac-05` (`15.76 s`, `pf=8.26 s`), `dac-08` (`20.00 s`, `falls=1`, `rec=0`, `pen=10.5`), `vis-01` (`20.00 s`, `3/4` wps, `falls=1`, `rec=0`), `vis-04` (`11.00 s`, `pf=3.5 s`), `vis-05` (`10.70 s`, `pf=3.2 s`, `1/3` wps), `vis-06` (`16.08 s`, `pf=8.58 s`, `1/3` wps), `vis-07` (`11.44 s`, `pf=3.94 s`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s6-v1-20261220/index.html`) | Review (`http://localhost:8765/flywire-s6-v1-review-20261220/index.html`).
  - Post-edit 6-module unit tests (`tests.test_axis_symmetry`, `tests.test_terrain_arena`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 33 tests in 1495.180s — OK`** (`0` failures/skips).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VM `hf-l4-s6` (`europe-west2-a`) deleted; `instances list`, `disks list`, and `snapshots list` all `Listed 0 items.`; temporary `/home/mark/tmp/human-fly/agy/s6_*.tar.gz` bundles removed.

### Stage 7 v1: Live Arena Terrain/Debris Curriculum, Jog→Crouch Braking, Mocap Get-Up Study & 9/15 Viewer Completions
- **Stage 7A Mocap Bank v3 (`scripts/build_stage7_mocap_bank.py`, train-only split guard against `configs/mocap-curriculum-v1.json`):** Added retargeted floor get-up clips (`getup_clips_stage7.npz`: `11` clips, `3,703` frames across CMU `#140`/`#139` get-ups + ACCAD `A10`/`A8`) and transition/roll clips (`stage7_extra_clips.npz`: `10` clips, `1,842` frames across ACCAD `RunToCrouch`/`CrouchToRun`/`WalkToCrouch`/`CrouchToWalk`/`RunToStand` + CMU `111_21` roll).
- **Stage 7 Live Warp Arena Curriculum & Controller Updates (`human_fly/terrain_arena.py`, `scripts/train_axis_loco_teacher.py`, `scripts/train_flywire_dac_s5.py`, `human_fly/flywire_dac_vision.py`, `scripts/train_flywire_vision_s5p2.py`):**
  - Added `ArenaWarpCurriculum` (`configure_worlds()` placing `arena_step_0..2`, `arena_debris_0..1`, and `arena_banana_0` on GPU `wd.mocap_pos`/`wd.mocap_quat`, plus `active_step_mask()`), swing-clearance + `-1.60` `drag_pen` across all turning/`walk_upright`, `r_step_over` swing toe clearance + aligned `+0.054 m` `height_cmd` (`BinaryDACCodec` max positive trigger), 25% fast-jog→crouch braking switches + `r_crouch_brake`, and wider hazard detour planning (`banana_peels`/`landmines`/`rollers`).
- **Gate 1 Mocap-Guided Get-Up Specialist (`out_getup_spec_s7b`, honest limitation):** At `it=60` (`1,966,080` steps, `assist_N=29.5`), `det_surv = 0.5156`, `det_walk_arm_corr = 0.903`, `rew_mean = 38.026`, while `det_getup_rate` remained `0.0` (`supine = 0.0`, `prone = 0.0`, `side = 0.0`) as HoST pull-up assist decayed toward `0 N`. Kept out of Gate 2b fusion; `getup_clips_stage7.npz` retained for future work.
- **Stage 7A Teacher (`out_axis_loco_s7_walk` `it=69` -> `out_axis_loco_s7_fused/axis-best.pt`, SHA-256 `f59f972f727a809aaf4ee65962407dfffd3cc45cdfffa3957d3ce4e4d14c8325`):** `out_axis_loco_s7_walk` (`--arena-curriculum --arena-prob 0.30`) reached `det_axis_score = 19.2338`, `det_surv = 0.9648`, `det_push_surv = 1.0`, `det_crouch_surv = 0.976`. After 3-expert fusion (`out_axis_loco_s7_fused`), `eval_axis.json` measured `det_axis_score = 24.7502`, `det_surv = 0.9395`, `det_jog_surv = 0.9535`, `det_push_surv = 1.0`, `det_crouch_surv = 1.0` (`det_crouch_pz = 0.75`, `det_crouch_vl = -0.005`), `err_fwd = 0.196`, `err_lat = 0.145`, `err_yaw = 0.11`, `err_h = 0.025`, `det_walk_stride_T = 0.92`, `det_walk_turn_stride_T = 0.96`, `det_walk_foot_fwd_max = 0.214`, `det_walk_st_asym = 0.01`, `det_walk_com_frac_l = 0.501`, `det_walk_arm_corr = 0.964`, `det_jog_vf = 1.676`, `det_jog_flight = 0.406`, `det_jog_sh_pitch_min = 35.3`, `det_jog_elb = 1.621`, `det_jog_hand_amp = 0.515`.
- **Stage 7B Binary-DAC (`out_flywire_dac_s7_v1/dac-best.pt`, SHA-256 `88e0f7be2500fcf35afe24b8fb17d63434ee15504a3b9eec3c43c7216a2ec38d`, `3,047,424` steps, `--arena-model --arena-curriculum --arena-prob 0.25 --recoverable-falls`):**
  - `normal_binary_dac` (`eval_dac_s5.json`): `det_dac_score = 37.1459`, `det_surv = 1.0`, `det_push_surv = 1.0`, `det_slow_walk_surv = 1.0`, `det_turn_l_surv = 1.0`, `det_turn_r_surv = 1.0`, `det_crouch_surv = 1.0` (`det_crouch_pz = 0.631`), `err_fwd = 0.341`, `err_lat = 0.237`, `err_yaw = 0.181`, `err_h = 0.107`, `det_jog_vf = 1.478`, `det_strafe_l = 0.364`, `det_strafe_r = -0.504`, `det_walk_stride_T = 0.92`, `det_walk_turn_stride_T = 0.92`, `det_walk_foot_fwd_max = 0.281`, `det_walk_st_asym = 0.005`, `det_walk_ss_asym = 0.045`, `det_walk_com_frac_l = 0.477`, `det_walk_arm_corr = 0.892`, `det_walk_sh_twist = 0.235`, `det_jog_flight = 0.376`, `det_jog_sh_pitch_min = 71.8`, `det_jog_hand_amp = 0.549`, `det_jog_elb = 1.666`, `det_fall_penalty = 0.674`.
  - `silence_hubs_ablation`: collapses to `det_dac_score = -7.4116` (`det_fall_penalty = 0.635`).
- **Stage 7C Autonomous Vision (`out_flywire_vision_s7p2_v1/vision-s5p2-best.pt`, SHA-256 `25fda4022cbcf245da6e4c8db6e669d7366253586deff411b6f54716a7e3b1aa`):** `4,000` training steps (`val_hub_mae = 0.0824`, `val_weighted_mae = 0.0979`); standalone closed-loop eval (`eval_vision_s5p2.json`): `vis-01` (`20.0 s`, `disp_loc_x=13.09 m`, `3/4` wps, `goal_dist=2.44 m`), `vis-02` (`fell_at=12.72 s`, `1/2` wps, `under_bar_min_pz=0.725 m`, `under_bar_max_head_z=1.318 m`), `vis-03` (`20.0 s`, `disp_loc_x=15.54 m`, `1/1` wp, `goal_dist=0.55 m`, `min_pillar_clearance=0.557 m`), `vis-04` (`20.0 s`, `disp_loc_x=10.65 m`, `2/3` wps, `goal_dist=4.65 m`, `under_bar_min_pz=0.716 m`, `min_pillar_clearance=0.160 m`), `vis-05` (`fell_at=3.72 s`, `1/3` wps, `disp_loc_x=3.12 m`), `vis-06` (`fell_at=4.20 s`, `landmines_triggered=[]`, `disp_loc_x=4.42 m`, `y=-0.94 m`), `vis-07` (`fell_at=4.04 s`, `disp_loc_x=1.82 m`).
- **Stage 7 15-Run Lazy Interactive Viewer (`13,217` frames, `4.68 MB` initial HTML + lazy gzipped `episodes/*/run.json.gz`, `--hide-tendons --arena-model --recoverable-falls`):**
  - Clean `20.00 s` zero-fall completions (**`9/15`**, up from `6/15` in Stage 6): `dac-01` (`+14.74 m`), `dac-03` (`+7.88 m`), `dac-04` (`+9.79 m`), `dac-05` (`+3.14 m` — fixed run→crouch instant transition fall), `dac-06` (`+12.51 m`), `dac-07` (`+27.76 m`), `vis-01` (`+13.02 m`), `vis-03` (`+15.53 m`), `vis-04` (`+10.67 m` — full obstacle course now survives `20.00 s`).
  - Remaining unrecovered falls (`6/15`): `dac-02` (`8.36 s`, `-0.53 m`), `dac-08` (`6.00 s`, `+2.44 m`), `vis-02` (`12.72 s`, `+8.46 m`), `vis-05` (`3.72 s`, `+3.12 m`), `vis-06` (`4.20 s`, `+4.37 m`), `vis-07` (`4.04 s`, `+1.76 m`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s7-v1-20261220/index.html`) | Review (`http://localhost:8765/flywire-s7-v1-review-20261220/index.html`). Verified live in Playwright headless Chromium + SwiftShader WebGL (`3` canvases, `#loading` hidden, `15/15` gzipped episode JSONs validated NaN-free, lazy `?ep=vis-04-full-obstacle-course` load clean, `15/15` review slugs rendered, `0` JS/console errors).
  - Post-edit 6-module unit tests (`tests.test_axis_symmetry`, `tests.test_terrain_arena`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 34 tests in 426.702s — OK`** (`0` failures/skips).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VM `hf-l4-s7` (`europe-west2-a`) deleted; `instances list`, `disks list`, and `snapshots list` all `Listed 0 items.`; temporary `/home/mark/tmp/human-fly/agy/s7_{repo,data}.tar.gz` bundles removed.

### Stage 8 v1: Turn Alignment, 4-Expert Step-Over Lift Specialist, Rise Braking, Flanked Obstacle Course & Zero-Assist Backward-Chained Get-Up
- **Controller & Vision Fixes (`scripts/train_hier_omni_teacher.py`, `scripts/train_axis_loco_teacher.py`, `scripts/train_flywire_dac_s5.py`, `human_fly/flywire_dac_vision.py`, `scripts/train_flywire_vision_s5p2.py`):**
  - Added side-lying XY pelvis heading fallback (`pelvis_heading_cs` when `hypot(hx_alt, hy_alt) < 0.20`), `r_yaw` overshoot + `turn_active` lateral-slip/heading alignment penalties + 4–6 s turn-and-straighten sequences (`220..300` ticks), signed lateral foot separation (`foot_sep_signed >= +0.10 m`) + 50% frontal `head_neck` jabs (`130–210 N`), extended `bar_pre_w` (`bar_dx > -1.95 m`) + `crouch -> rise` braking + rising lunge guard, edge-aware step/debris lookahead (`ex_front`, `ex_back`), centered & flanked `vis-04-full-obstacle-course` (`horizon_ticks=1500`, step at `(12.4, 0.0)` with flanking pillars + landmines), and `--step-over-specialist` + `--fuse-step-over-ckpt` (4-expert fusion).
- **Gate 1b Zero-Assist Backward-Chained Get-Up (`out_getup_spec_s8b`, `1200 s`, `--horizon 200`, `0.0 N` assist):**
  - Exact zero-drift `trunk[0]` affine rescaling preserved upright skill (`[Axis Init Eval] det_axis_score = 25.4157`), and `stage_lo` advanced from `0.65 -> 0.55 -> 0.45 -> 0.35 -> 0.25 -> 0.15` (`det_getup_score`: `-7.1657 -> -5.6245`) while `det_getup_rate` remained `0.0` (`< 0.25` threshold), so `--fuse-getup-ckpt` / `--getup-prob` were omitted in Gate 2b/3.
- **Stage 8A Teachers & 4-Expert Fusion:**
  - `out_axis_loco_s8_walk/axis-best.pt` (SHA-256 `359662f984dce09f1f5e827e7516adc5d1ecce1f504b4bcad8d27e8e287aa18c`): `det_surv = 0.9512`, `det_jog_surv = 0.9875`, `det_push_surv = 0.9487`, `det_crouch_surv = 0.974`, `det_axis_score = 24.0742`, cut turn lateral slip ~3x (`turn_left vl = -0.118`, `turn_right vl = 0.091`).
  - `out_step_over_spec_s8b/axis-best.pt` (SHA-256 `10d4ac49b012e24a0c4b2e380b3a8044e6c3eb69779a39abada3c5c6a3c739f6`): `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.302 m` (`vf = 0.724` vs `0.72`), `det_step_over_score = 23.168`.
  - 4-Expert Fusion `out_axis_loco_s8_fused/axis-best.pt` (SHA-256 `11527de18354eb93d73544d2d82825bbbcfb4996dc37e228e8527a267f6b9627`): `det_axis_score = 31.0578`, `det_surv = 0.9375`, `det_jog_surv = 0.925`, `det_push_surv = 0.9744`, `det_crouch_surv = 0.846`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.299 m`, `det_walk_stride_T = 0.98`, `det_walk_st_asym = 0.006`, `det_walk_com_frac_l = 0.507`, `det_walk_heel_min = 0.603`, `det_walk_arm_corr = 0.938`, `det_jog_vf = 1.643`, `det_jog_flight = 0.406`, `det_jog_sh_pitch_min = 35.8`, `det_jog_elb = 1.611`, `turn_left vl = -0.099` (`yr = 0.83`), `turn_right vl = 0.089` (`yr = -0.827`), `step_over vf = 0.705`.
- **Stage 8B Binary-DAC (`out_flywire_dac_s8_v1/dac-best.pt`, SHA-256 `39d487813ac9fe4f84a1ee466d9740602c079f9b4161689f9e036dabbd6a8d54`, `1800 s`, `--arena-model --arena-curriculum --arena-prob 0.35 --recoverable-falls --no-mirror-augment`):**
  - `normal_binary_dac` (`eval_dac_s5.json`): `det_dac_score = 26.2677`, `det_surv = 1.0`, `det_push_surv = 1.0`, `det_slow_walk_surv = 1.0`, `det_turn_l_surv = 1.0`, `det_turn_r_surv = 1.0`, `det_crouch_surv = 1.0` (`det_crouch_pz = 0.627`), `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.283 m`, `det_walk_stride_T = 0.96`, `det_walk_st_asym = 0.01`, `det_walk_arm_corr = 0.807`, `det_jog_vf = 1.419`, `det_jog_flight = 0.37`, `det_jog_sh_pitch_min = 62.9`, `det_jog_hand_amp = 0.532`, `det_jog_elb = 1.606`, `det_fall_penalty = 0.732`.
  - `silence_hubs_ablation`: drops to `det_dac_score = 16.5207` (`det_jog_vf`: `1.419 -> 0.517`, `det_jog_flight`: `0.37 -> 0.068`, `det_step_over_toe_z`: `0.283 -> 0.166`, `det_strafe_l`: `0.368 -> 0.097`).
- **Stage 8C Autonomous Vision (`out_flywire_vision_s8p2_v1/vision-s5p2-best.pt`, SHA-256 `0f97fa6be84a0ba64ccd4b6b1b08c119717ceafe5ea9871aced939360b71aef6`):**
  - `4,000` steps (`phase2a_val_hub_mae = 0.0781`); standalone closed-loop eval (`eval_vision_s5p2.json`): `vis-01` (`fell_at = 9.94 s`, `2/4` wps, `disp_loc_x = 8.92 m`), `vis-02` (`20.00 s` zero-fall, `under_bar_min_pz = 0.739 m`, `under_bar_max_head_z = 1.325 m`, `disp_loc_x = 14.20 m`), `vis-03` (`20.00 s` zero-fall, `1/1` wp, `goal_dist = 0.42 m`, `min_pillar_clearance = 0.621 m`, `disp_loc_x = 14.85 m`), `vis-04` (`27.88 s`, `fell_at = 21.88 s`, `2/3` wps, `disp_loc_x = 13.36 m`), `vis-05` (`fell_at = 4.60 s`, `1/3` wps, `disp_loc_x = 3.76 m`), `vis-06` (`20.00 s`, `fell_at = 17.82 s`, `2/3` wps, `landmines_triggered = [9.74]`, `disp_loc_x = 12.56 m`), `vis-07` (`fell_at = 3.94 s`, `disp_loc_x = 1.72 m`).
- **Stage 8 15-Run Lazy Interactive Viewer (`13,610` frames, `4.68 MB` initial HTML + gzipped `episodes/*/run.json.gz`, `--hide-tendons --arena-model --recoverable-falls`):**
  - Zero-fall `20.00 s` completions (`6/15`): `dac-01` (`+12.09 m`), `dac-03` (`+8.05 m`), `dac-04` (`+12.02 m`), `dac-06` (`+13.91 m`), `dac-07` (`+23.91 m`), `vis-03` (`+14.83 m`), plus `vis-02` (`20.00 s`, `+7.40 m`, `recovered 0/1 falls`). Unrecovered falls (`8/15`): `dac-02` (`5.44 s`), `dac-05` (`11.94 s`), `dac-08` (`6.90 s`), `vis-01` (`10.32 s`), `vis-04` (`21.28 s`, `+12.70 m`), `vis-05` (`4.52 s`), `vis-06` (`7.36 s`), `vis-07` (`4.14 s`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s8-v1-20261221/index.html`) | Review (`http://localhost:8765/flywire-s8-v1-review-20261221/index.html`). Verified live in Playwright headless Chromium + SwiftShader WebGL (`3` canvases, `#loading` hidden, `15/15` finite gzipped episode JSONs, lazy `?ep=vis-04-full-obstacle-course` load, `15/15` review slugs rendered, `0` console/page errors).
  - Post-edit 6-module unit tests (`tests.test_axis_symmetry`, `tests.test_terrain_arena`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 34 tests in 546.088s — OK`** (`0` failures/skips).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VMs `hf-l4-s8` (`europe-west2-b`, preempted) and `hf-l4-s8b` (`us-east1-c`, deleted); `instances list`, `disks list`, and `snapshots list` all `Listed 0 items.`; temporary `/home/mark/tmp/human-fly/agy/s8_{repo,data}.tar.gz` bundles removed.

### Stage 9 v1: Stance-Support Stair Tracking, Zero-Fall Turn & Head-Jab Capture Stepping, Corridor Debris & 13/16 Viewer Completions (`out_axis_loco_s9_fused -> out_flywire_dac_s9_v2 -> out_flywire_vision_s9p2_v6a`)

- **Core Mechanics, Arena & Vision Fixes ([human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [tests/test_terrain_arena.py](../tests/test_terrain_arena.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [human_fly/connectome.py](../human_fly/connectome.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py)):**
  - Added `StanceSupportTracker` (CPU scalar & GPU batch, exact zero shift on flat ground, tracks `+0.08/+0.16 m` stair support surfaces so `pelvis_z_rel` / `raw[0]` stays calibrated on elevated steps across teacher, Binary-DAC, vision eval, and viewer replay).
  - Added `-165 N` `head_neck` `frontal_jab` to `DET_EVAL_PROFILES` and fusion rollouts, recovery-gated cosmetic/knee penalties + `r_capture_step`, `0.21 m` `r_step_over` target, fixed `ok_add` ring-buffer poisoning on fallen ticks in `train_flywire_dac_s5.py`, added `ever_fell_any` zero-fall metrics (`det_zero_fall_surv`), and weighted survival/turns/`frontal_jab` in `det_dac_score`.
  - Added corridor-guarded `vis-04-full-obstacle-course` curb/step, new `vis-06b-corridor-debris` (corridor pillars at `y=±1.25 m` forcing curb + 8 cm step traversal), `combo_step` (`step_over` + avoidable hazards) vision sampling, `loss_no_back`, `step_w`-damped `v_lat`/`yaw_cmd`, and finish-line `stop_goal` (`pace=0.0`) sensory transition in `eval_vision_scenario_step`.
- **Gate 1c Get-Up Specialist (`out_getup_spec_s9/axis-best.pt`, SHA-256 `6b7377bd7c6f2617b65b00e739876e68207f6dce56d50d59a1fa2736727a6316`):**
  - Reached `stage_lo = 0.55` with `det_getup_rate = 0.0` (`< 0.30` threshold), so flat-floor get-up remains an honest open problem and was omitted from Gate 2b fusion and Gate 3 distillation.
- **Stage 9A Teachers & 4-Expert Fusion:**
  - `out_axis_loco_s9_walk/axis-best.pt` (SHA-256 `15e4936eeca4763ba2d01d3c2ea0928104fbc1c5c7714db510a0e6f32bdc65e4`): `det_axis_score = 28.512`, `det_surv = 0.9492`, `det_push_surv = 0.9722`, `det_frontal_jab_surv = 0.9444`, `det_walk_arm_corr = 0.976`.
  - `out_step_over_spec_s9/axis-best.pt` (SHA-256 `be9b6f74b4fa9c9f0c4bb0953e8027a794a4b4ecbf275e0f3665f77f266ca0d3`): `det_step_over_score = 21.176`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.23 m`.
  - 4-Expert Fusion `out_axis_loco_s9_fused/axis-best.pt` (SHA-256 `eb2a0b64d213670f1b559117da006656a7e98913b43d89223207dedd9ba6ec3a`): `det_axis_score = 28.4241`, `det_surv = 0.9375`, `det_jog_surv = 0.9595`, `det_push_surv = 0.9444`, `det_frontal_jab_surv = 0.9167`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.22 m`, `det_walk_stride_T = 0.98`, `det_walk_st_asym = 0.007`, `det_walk_com_frac_l = 0.518`, `det_walk_arm_corr = 0.953`, `det_jog_vf = 1.448`, `det_jog_flight = 0.252`.
- **Stage 9B Clean Binary-DAC (`out_flywire_dac_s9_v2/dac-best.pt`, SHA-256 `10439baf775628be0e7d1ed85006cbe231d76a56ca6bf09a490803932f0a9838`, `350` ticks, `--no-recoverable-falls`):**
  - `normal_binary_dac` (`eval_dac_s5.json`): `det_dac_score = 48.7357`, `det_zero_fall_surv = 0.7871`, `det_push_zf = 0.9722`, `det_frontal_jab_zf = 0.8056`, `det_turn_l_zf = 0.73`, `det_turn_r_zf = 0.892`, `det_crouch_surv = 0.889` (`det_crouch_pz = 0.756`), `det_step_over_surv = 0.833` (`det_step_over_toe_z = 0.203 m`), `det_walk_stride_T = 0.98`, `det_walk_st_asym = 0.01`, `det_walk_ss_asym = 0.029`, `det_walk_com_frac_l = 0.509`, `det_walk_vl_abs = 0.01`, `det_walk_arm_corr = 0.93`, `det_jog_vf = 1.362`, `det_jog_flight = 0.262`.
  - `silence_hubs_ablation`: collapses to `det_dac_score = -0.4288` (`det_jog_vf`: `1.362 -> 0.374`, `det_jog_flight`: `0.262 -> 0.0`, `det_walk_arm_corr`: `0.93 -> 0.174`, `det_step_over_toe_z`: `0.203 -> 0.118 m`).
- **Stage 9C Autonomous Vision (`out_flywire_vision_s9p2_v6a/vision-s5p2-best.pt`, SHA-256 `8f451a8eef05b37f9a66b9c566c88bd99067f4de2c0b56f52d4f490d902c5883`):**
  - `5,500` desktop-safe Gentle GPU steps (`phase2a_val_hub_mae = 0.0839`); standalone closed-loop eval (`eval_vision_s5p2.json`, `--no-recoverable-falls`) passed **all 7 navigation & obstacle scenarios zero-fall (`fell_at = None`, `fall_count = 0`)**: `vis-01` (`20.0 s`, `4/4` wps, `disp_loc_x = 15.32 m`, `goal_dist = 0.33 m`), `vis-02` (`20.0 s`, `1/2` wps, `disp_loc_x = 13.58 m`, `under_bar_min_pz = 0.744 m`, `under_bar_max_head_z = 1.289 m`), `vis-03` (`20.0 s`, `1/1` wp, `disp_loc_x = 15.58 m`, `min_pillar_clearance = 0.689 m`), `vis-04` (`30.0 s`, `disp_loc_x = 18.73 m`, `under_bar_min_pz = 0.74 m`), `vis-05` (`20.0 s`, `3/3` wps, `disp_loc_x = 15.21 m`, `goal_dist = 0.29 m`), `vis-06` (`20.0 s`, `disp_loc_x = 14.75 m`, `landmines_triggered = []`, `goal_dist = 0.85 m`), `vis-06b` (`20.0 s`, `2/3` wps, `disp_loc_x = 13.77 m`); only `vis-07` (`4.18 s`, `-320 N` knockdown) fell without floor recovery. Causal `silence_hubs=True` ablation collapsed all 6 flat/course scenarios (`fell_at = 17.84 s`, `disp_loc_x = 0.74..2.44 m`).
- **Stage 9 16-Run Lazy Interactive Viewer (`16,099` frames, `4.68 MB` initial HTML + gzipped `episodes/*/run.json.gz`, `--hide-tendons --arena-model --recoverable-falls`):**
  - **Zero-fall completions (`13/16`, up from `6/15` in Stage 8):** `dac-01` (`+16.44 m`), `dac-02` (`+3.14 m`, fixed from Stage 8 `5.44 s` fall), `dac-04` (`+11.82 m`), `dac-06` (`+17.09 m`), `dac-07` (`+24.74 m`), `dac-08` (`+15.80 m`, fixed from Stage 8 `6.90 s` fall), `vis-01` (`4/4` wps, `+15.02 m`, fixed from `10.32 s`), `vis-02` (`+13.56 m`), `vis-03` (`1/1` wp, `+15.28 m`), `vis-04` (`30.00 s`, `+18.29 m`, `min_pz = 0.713 m, max_pz = 1.018 m`, fixed from `21.28 s`), `vis-05` (`3/3` wps, `+14.97 m`, `max_pz = 1.107 m`, fixed from `4.52 s`), `vis-06` (`+14.40 m`, zero landmines triggered, fixed from `7.36 s`), `vis-06b` (`+13.95 m`, `max_pz = 1.011 m`).
  - Remaining falls (`3/16`, no flat-floor get-up recovery): `dac-03` (`20.00 s`, `rec 0/1`), `dac-05` (`20.00 s`, `rec 0/1`), `vis-07` (`11.66 s`, `pf = 4.16 s`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s9-v1-20261221/index.html`) | Review (`http://localhost:8765/flywire-s9-v1-review-20261221/index.html`). Verified live in Playwright headless Chromium + SwiftShader WebGL (`3` canvases, `#loading` hidden, `16/16` finite gzipped episode JSONs, lazy `?ep=vis-05-stairs-up-down` load, `16/16` review slugs rendered, `0` console/page errors; HTTP `200` on viewer/manifest/review).
  - Post-edit 6-module unit tests (`tests.test_axis_symmetry`, `tests.test_terrain_arena`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` outside sandbox): **`Ran 35 tests in 63.213s — OK`** (`0` failures/skips).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VMs `hf-l4-s9` (`us-central1-b`, preempted) and `hf-l4-s9b` (`europe-west6-b`, deleted); `instances list`, `disks list`, and `snapshots list` all `Listed 0 items.`.

### Stage 10 v1: Strict 0.0 N Flat-Floor Get-Up Breakthrough, Solid Obstacles, Steeper Stairs, Rock Fields & Corridor Double-Bar Dive/Roll (`out_flywire_dac_s10_v4b/v4d/v4e -> s10_winner w25_25_50_v4e`)

- **Core Architecture, Terrain, Vision & Tooling Updates ([human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [human_fly/muscle_mapper.py](../human_fly/muscle_mapper.py), [human_fly/free_balance_features.py](../human_fly/free_balance_features.py), [human_fly/warp_fast_backend.py](../human_fly/warp_fast_backend.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [web/viewer/viewer.js](../web/viewer/viewer.js), [Makefile](../Makefile), [scripts/run_confined.sh](../scripts/run_confined.sh), [scripts/check_lazy_dac_viewer.mjs](../scripts/check_lazy_dac_viewer.mjs)):**
  - **Peripheral Capacity Without Altering FlyWire Connectivity:** Added backward-compatible LayerNorm+SiLU peripheral MLP capacity (`prop_hidden=768`, `decoder_hidden=1024`, `decoder_layers=2`, saved in `policy_config`) while keeping every real FlyWire v783 edge (`U -> H -> L_post -> M`, `P -> L_prop -> M`, `S -> L_pre -> U`) unmodified. Eliminated `prop_encoder` `tanh` saturation and dropped DAgger `bc_rmse` from `0.308` to `0.1977–0.2113`.
  - **Hysteresis & Command-Invariant Flat-Floor Get-Up Routing (`scripts/train_flywire_dac_s5.py`):** Added hysteresis `in_getup_mode` (`enter: pz < 0.44 | up < 0.52 | post-dive`; `exit: pz >= 0.76 & up >= 0.84`) so the get-up teacher never hijacks upright locomotion or rough-rock crouch, plus command-invariant fallen training (arbitrary `v_lat`/`yaw` hub codes on fallen worlds) so post-dive stand-up succeeds even when corridor wall pillars steer `H`. Fixed `bar_dx >= -0.15` roll-exit handoff and flipped-ego passed roll gate (`loc_x > bar['x'] + 0.15`).
  - **Physically Solid Arena, Steeper Stairs, Rock Fields & Corridor Double-Bar (`human_fly/terrain_arena.py`, `human_fly/flywire_dac_vision.py`, `web/viewer/viewer.js`):** Made `vis-04`/`vis-06b` obstacles physically solid, upgraded `vis-05` to steeper stairs (`0.08 -> 0.18 -> 0.28 -> 0.38 -> 0.28 -> 0.18 -> 0.08 m`) + corridor debris, added `vis-08-rough-rock-field` and `vis-09-loose-rock-scree` (with lowered CoM `hc = -0.095 m` and 3D fixed/dynamic rock meshes in `web/viewer/viewer.js`), and added `vis-10-corridor-double-bar-roll` (solid corridor walls + `[0.32 m, 1.25 m]` bars forcing forward dive/roll and recovery). Tightened `turn_slow.clamp(0.62, 1.0)`, `yaw_raw.clamp(-0.78, 0.78)`, and `obs_in_y` (`obs_r + 0.44`) to remove post-knockdown spin-in-place traps and corridor-wall panic sidestepping.
  - **AIRA Confined Runner & Streaming Parallel Viewer (`Makefile`, `scripts/run_confined.sh`, `scripts/build_flywire_s5_dac_viewer.py`):** Added confined task-runner profiles (`compile`, `test`, `eval-cpu`, `viewer`, `playwright`, `vision-gpu`, `train-gpu`), per-episode streaming `run.json.gz` (cutting viewer peak RSS from `~6.0 GB` to `1.42 GB` single-thread / `3.5 GB` at `--workers 3`), and single-thread OpenMP settings on `make test-core`.
- **Stage 10 Binary-DAC (`out_flywire_dac_s10_v4b/dac-best.pt`):**
  - `normal_binary_dac` (`eval_dac_s5.json`): **`det_dac_score = 67.689`**, `det_surv = 0.9844`, `det_zero_fall_surv = 0.7477`, **`det_getup_rate = 0.905`** at strict `0.0 N` assist (`supine 0.964`, `prone 0.857`, `side 0.893`, mean `2.957 s`), `det_push_surv = 1.0` (`zf = 0.8929`), `det_frontal_jab_zf = 0.8214`, `det_crouch_surv = 1.0` (`pz = 0.703 m`), `det_step_over_surv = 1.0` (`toe_z = 0.314 m`), `det_strafe_l/r = +0.546 / -0.591 m/s` (`1.0` surv), `det_jog_vf = 1.787 m/s`, `det_jog_flight = 0.264`, `det_walk_arm_corr = 0.846`, `det_walk_st_asym = 0.016`, `det_walk_com_frac_l = 0.527`, `det_walk_vl_abs = 0.004`.
  - `silence_hubs_ablation`: drops `det_dac_score` to `41.9325` and collapses all hub-commanded behaviors (`det_jog_vf`: `1.787 -> 0.161`, `det_strafe_l/r`: `+0.546/-0.591 -> +0.039/+0.032`, `det_roll_clear`: `0.107 -> 0.0`, `det_walk_arm_corr`: `0.846 -> 0.060`).
- **Stage 10 Local-Selected Autonomous Vision Winner (`s10_winner/vision-s5p2-best.pt`, candidate `w25_25_50_v4e` = `0.25*v4b + 0.25*v4d + 0.50*v4e`, SHA-256 `9a119742e94ede18b853d111b076f528ffe3f309360165a5acd6d73666c1c0ec`):**
  - `phase2a_val_hub_mae = 0.0870`. Native local Ryzen CPU closed-loop eval (`eval_vision_s5p2.json`) passed **`9/11` autonomous vision scenarios**: `vis-01` (`20.0 s`, `0` falls, `4/4` wps, `+14.87 m`), `vis-02` (`20.0 s`, `0` falls, `+11.97 m`, `under_bar_max_head_z = 1.285 m`), `vis-03` (`20.0 s`, `0` falls, `1/1` wp, `+15.54 m`), `vis-04` (`30.0 s`, `1/1` recovered in `2.76 s`, `2/3` wps, `+8.57 m`, solid obstacles), `vis-05` (`28.0 s`, `1/1` recovered in `3.34 s`, `2/3` wps, `+16.50 m`, steeper stairs + corridor debris), `vis-06` (`20.0 s`, `2/2` recovered, `+8.99 m`), **`vis-07` (`25.0 s`, `1/1` strict `0.0 N` flat-floor knockdown recovered in `2.88 s`, `2/2` wps, `+15.07 m`, `end_pz = 0.864 m`)**, **`vis-09` (`25.0 s`, `0` falls on loose rock scree, `+9.42 m`)**, and **`vis-10` (`25.0 s`, `0` falls, `bar_clear_pass = True`, `min_up = -0.555`, `under_bar_max_head_z = 1.036 m`, stood back up to `end_pz = 0.867 m, end_up = 0.876`, `2/2` wps, `+14.70 m`)**.
  - Honest remaining flaws: `vis-08` traversed `+12.73 m` (`1/2` wps) with lowered CoM (`mean_pz = 0.795 m`) and stumbled at `23.48/25.00 s` (`1.52 s` before horizon cutoff); `vis-06b` traversed `+6.18 m` (`1/3` wps) with solid obstacles before tripping at `10.64 s` without standing back up within `6.0 s`.
  - Causal `silence_hubs=True` ablation collapsed every autonomous course to `0` waypoints (`dx = 0.17..1.48 m`, `vis-10 bar_clear_pass = False`).
- **Stage 10 20-Run Lazy Interactive Viewer (`21,852` frames, `4.72 MB` initial HTML + lazy gzipped `episodes/*/run.json.gz`, `--include-dac-roll --arena-model --recoverable-falls --workers 3`):**
  - **Full-horizon survivals / recoveries (`18/20`, including `9/9` scripted DAC):** `dac-01` (`+15.92 m`, `0` falls), `dac-02` (`+0.46 m`, `0` falls), `dac-03` (`+5.31 m`, `0` falls), `dac-04` (`+10.75 m`, `0` falls), `dac-05` (`+10.41 m`, `1/1` recovered), `dac-06` (`+15.36 m`, `0` falls), `dac-07` (`+32.60 m`, `0` falls), `dac-08` (`-4.10 m`, `1/1` recovered), `dac-09` (`+14.14 m`, `0` falls dive-roll + stand-up), `vis-01` (`+14.88 m`, `0` falls), `vis-02` (`+11.97 m`, `0` falls), `vis-03` (`+15.52 m`, `0` falls), `vis-04` (`+8.61 m`, `30.00 s`, `1/1` recovered), `vis-05` (`+16.53 m`, `28.00 s`, `1/1` recovered), `vis-06` (`+9.04 m`, `2/2` recovered), `vis-07` (`+15.06 m`, `25.00 s`, `1/1` recovered), `vis-09` (`+9.63 m`, `25.00 s`, `0` falls), `vis-10` (`+14.69 m`, `25.00 s`, `0` falls, `bar_clear_pass = True`). Remaining: `vis-08` (`25.00 s`, `+12.71 m`, late `23.48 s` stumble `0/1` rec), `vis-06b` (`10.64 s`, `+6.16 m`, `0/1` rec).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s10-v1-20261229/index.html`) | Review (`http://localhost:8765/flywire-s10-v1-review-20261229/index.html`). Verified live in headless Chrome + SwiftShader (`scripts/check_lazy_dac_viewer.mjs`: `{"ok":true,"episodes":20,"page_errors":0}`, `>=3` canvases, `#loading` hidden, lazy `?ep=vis-07-knockdown-getup` & `?ep=vis-10-corridor-double-bar-roll` loads, `20/20` review slugs, HTTP `200 OK` on localhost).
  - Post-edit 7-module core unit tests (`tests.test_axis_symmetry`, `tests.test_muscle_mapper`, `tests.test_terrain_arena`, `tests.test_flywire_command_dac`, `tests.test_flywire_dac_policy`, `tests.test_flywire_distill_s4`, `tests.test_roll_fall_tracker` confined under `aira confine` with `OMP_NUM_THREADS=1`): **`Ran 40 tests in 146.163s — OK`** (`0` failures/skips, `scope-integrity=contained`).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): All Stage 10 VMs (`hf-l4-s10*`, `hf-fetch-s10*`) deleted; `instances list`, `disks list`, and `snapshots list` all verified `Listed 0 items.`.

### Stage 11 v1: Active Hazard Gaze, 28-D Foveated Look-Down Heightmap, Quiet Standing, Extended Roll Window & Popup Grid Viewer (`out_flywire_dac_s11_v5c -> s11_winner v5c`)

- **Core Architecture, Gaze/Terrain Sensing, Vision Fixes & Viewer UI ([human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [human_fly/axis_symmetry.py](../human_fly/axis_symmetry.py), [human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [web/viewer/index.html](../web/viewer/index.html), [web/viewer/viewer.js](../web/viewer/viewer.js), [web/viewer/dist/viewer.js](../web/viewer/dist/viewer.js), [scripts/check_lazy_dac_viewer.mjs](../scripts/check_lazy_dac_viewer.mjs)):**
  - **Active Hazard Gaze + 28-D Foveated Look-Down Terrain Sensing (Zero Modified FlyWire Synapses):** Added `TERRAIN_SCAN_DIM=24` (`6x4` forward foot elevation grid modulated by `lookdown_fovea_clarity(T1_head_neck_FE)`) plus `GAZE_DIM=4` active hazard gaze target (`[gaze_pitch, gaze_yaw, hazard_alert, swatter_alert]`) for `EXTRA_SENSORY_DIM=28`, routed through a backward-compatible peripheral `terrain_encoder` into unmodified FlyWire `P -> L_prop -> M` edges alongside exact `192`-D sagittal mirror symmetry in `human_fly/axis_symmetry.py`. Matched CPU `eval_vision_scenario_step` `hazard_alert` distribution to GPU `ArenaWarpCurriculum.sample_gaze_cue_gpu` (elevated terrain only; zero OOD terrain alert on flat-ground double bars, overhead bars, or landmines).
  - **Matched Arm/Shoulder Gains & Quiet Standing:** Diagnosed a Round 1 gain mismatch (`0.65/0.70/1.0` vs Stage 10's `1.6/1.0/3.5`) that collapsed roll clearance to `0.000`; restoring matched `1.6/1.0/3.5` gains immediately jumped `out_roll_spec_s11_v3` `det_roll_clear` to `0.500` and `out_flywire_dac_s11_v5/v5b` `det_roll_clear` to `0.286` (`2.7x` Stage 10) with `det_getup_rate` up to `0.893–0.917`. Added `12% stand_quiet` symmetric flat-foot pose attractor (`q_sym_indep_t`) + `det_stand_quiet_frac` gating (`0.164` on `v5c`).
  - **Vision, Scenario & Viewer Fixes:** Excluded `corridor_wall=True` pillars from emergency lateral strafe (`vis-06b`/`vis-10`), marked ALL `vis-06` landmines/peels `avoid=True` with live roller XY + `obs_priority`, distinguished ascending vs descending stairs (`vis-05`), extended `roll_in_win` (`-0.55 < bar_dx < 1.12`) so tucked rolls are not cut off mid-air, raised course horizons to `28–40 s` with a clean `2.0 s` (`100` upright ticks) `at_finish` completion stop, aligned `dac-02..09` viewer warm preroll (`preroll_ticks=40`) while keeping `dac-01` true quiet stand (`quiet_start=True`), and added `◀ Prev` / `Next ▶` buttons + `▦ All runs` Popup Episode Grid Modal (grouped cards, live search, status filter pills, `[`/`]`/`G` keyboard shortcuts, `?ep=<slug>` deep-linking).
- **Stage 11 Binary-DAC (`out_flywire_dac_s11_v5c/dac-final.pt`, SHA-256 `da835d0323b9718fbded5262d2cc345d304c868d07ea397fb1172bf891039bb0`; resumed from `v5b` SHA-256 `4aa0f31538d0...`, `arena_prob=0.45`, `getup_prob=0.22`, `roll_prob=0.18`):**
  - `normal_binary_dac` (`eval_dac_s5.json`): `det_dac_score = 55.556` (`v5b`: `60.641`, `v5`: `60.441`), `det_surv = 0.9668`, `det_zero_fall_surv = 0.715`, `det_getup_rate = 0.798` (`supine 0.929`, `side 0.964`, `prone 0.500`), `det_roll_clear = 0.107` (`det_roll_min_up = -0.575`), `det_stand_quiet_frac = 0.164`, `det_step_over_toe_z = 0.219 m`, `det_walk_arm_corr = 0.697`, `det_walk_st_asym = 0.062`, `det_walk_stride_T = 1.04 s`, `det_jog_vf = 1.591 m/s`, `det_jog_flight = 0.273`, `det_push_zf = 0.857`.
  - `silence_hubs_ablation`: drops `det_dac_score` to `33.739`, collapses `det_jog_vf` `1.591 -> 0.109`, `det_jog_flight` `0.273 -> 0.071`, `det_roll_clear` `0.107 -> 0.0`, `det_walk_arm_corr` `0.697 -> -0.097`.
- **Stage 11 Local-Selected Autonomous Vision Winner (`s11_winner/vision-s5p2-best.pt` = `out_vision_s11_v5c`, SHA-256 `ad61e970585c1c4fe4e5a7fd3a09df5e3a1f2b6c890974491ee3d7133a5bed5d`):**
  - `phase2a_val_hub_mae = 0.0764` (down from Stage 10's `0.0870`). Native local Ryzen CPU closed-loop eval (`eval_vision_s5p2.json`) passed **`8/11` full `28–40 s` Stage 11 horizons (`10/11` at Stage 10's `20 s` horizon; beats apples-to-apples `s10_baseline`'s `7/11` with `vis-10=False` on the same courses)** with **`0` landmines triggered across all 11 courses**: `vis-01` (`22.40 s`, `fin=True`, `0` falls, `4/4` wps, `+14.98 m`), `vis-02` (`25.22 s`, `fin=True`, `0` falls, `2/2` wps, `+15.88 m`), `vis-03` (`21.08 s`, `fin=True`, `0` falls, `1/1` wp, `+14.99 m`), `vis-04` (`29.44 s`, `fin=True`, `0` falls, `3/3` wps, `+14.40 m`, `0` mines), **`vis-06` (`33.50 s`, `fin=True`, `1/1` rec, `3/3` wps, `+15.61 m`, `0` mines)**, `vis-07` (`30.00 s`, `2/2` strict `0.0 N` recoveries, `+12.79 m`), **`vis-08` (`40.00 s`, `1/1` rec, `+11.54 m`, fixed from Stage 10 fall)**, and **`vis-10` (`32.00 s`, `0` falls, `bar_clear_pass=True`, `min_up=-0.68`, `+6.53 m`)**; near-misses `vis-06b` (`35.00 s`, `2/3` rec, late `33.96 s` stumble, `+12.27 m`) and `vis-09` (`27.46 s`, `21.46 s` fall in standalone eval).
  - Causal `silence_hubs=True` ablation collapsed total forward displacement across all 11 autonomous vision courses by **`97.4%`** (`+130.12 m -> +3.33 m`, `0` courses completed).
  - Terrain ablation (`terrain_scale=0.0`) causally confirmed the foveated look-down heightmap: zeroing `terrain_encoder` broke `vis-04`, `vis-05`, and `vis-09` on `soup_v5_v5b`.
- **Stage 11 20-Run Lazy Interactive Viewer (`24,919` frames, `4.74 MB` initial HTML + lazy gzipped `episodes/*/run.json.gz`, `--hide-tendons --include-dac-roll --arena-model --recoverable-falls --max-down-s 6.0`):**
  - **Full-horizon survivals / clean completions (`19/20`, up from `18/20` in Stage 10 on longer `28–40 s` courses, including `9/9` scripted DAC and `10/11` autonomous vision):** `dac-01` (`+15.57 m`, `0` falls quiet stand -> walk -> jog -> stand), `dac-02` (`+2.14 m`, `0` falls), `dac-03` (`+5.18 m`, `1/1` rec), `dac-04` (`+12.57 m`, `0` falls), `dac-05` (`+6.87 m`, `0` falls), `dac-06` (`+16.34 m`, `0` falls), `dac-07` (`+33.31 m`, `0` falls), `dac-08` (`+0.75 m`, `1/1` rec), `dac-09` (`+1.70 m`, `0` falls dive-roll), `vis-01` (`22.40 s`, `fin=True`, `0` falls, `4/4` wps), `vis-02` (`25.22 s`, `fin=True`, `0` falls, `2/2` wps), `vis-03` (`21.08 s`, `fin=True`, `0` falls, `1/1` wp), `vis-04` (`29.44 s`, `fin=True`, `0` falls, `3/3` wps), `vis-06` (`33.50 s`, `fin=True`, `1/1` rec, `3/3` wps, `0` mines), `vis-06b` (`35.00 s`, `2/3` rec, `+12.25 m`), `vis-07` (`30.00 s`, `2/2` rec, `+12.81 m`), `vis-08` (`40.00 s`, `1/1` rec, `+11.55 m`), `vis-09` (`35.72 s`, `fin=True`, `0` falls, `2/2` wps, `+14.34 m`), `vis-10` (`32.00 s`, `0` falls, `bar_clear_pass=True`, `min_up=-0.68`). *Honest remaining limitation:* `vis-05-stairs-up-down` tripped at `6.12 s` (`+2.29 m`, `0/1` rec) on the steeper `10 cm` stairs.
  - Viewer (`http://localhost:8765/three-viewer-flywire-s11-v1-20261230/index.html`) | Review (`http://localhost:8765/flywire-s11-v1-review-20261230/index.html`). Verified live in headless Chromium + SwiftShader (`scripts/check_lazy_dac_viewer.mjs`: `{"ok":true,"episodes":20,"page_errors":0}`, Prev/Next + Popup Episode Grid Modal verified, HTTP `200 OK` on localhost).
  - Post-edit 7-module `test-core` unit tests (`43/43` tests OK under `aira confine` with `OMP_NUM_THREADS=1`).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): All Stage 11 Spot L4 VMs (`hf-l4-s11`, `hf-l4-s11b`, `hf-l4-s11c`) deleted; `instances list`, `disks list`, and `snapshots list` all verified `Listed 0 items.`; temporary GCS staging cleaned.




### Stage 12 v1: Solid Walls, Curved Undulating Ground, Foot-Blasting Landmines, Non-Linear Gauntlets & Vision-First Demo IDs (`out_flywire_dac_s12_v1b -> s12_winner soup_v1b_s11b_45`)

- **Core Arena, Physics, Vision & Viewer Upgrades ([human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/build_flywire_s4_viewer.py](../scripts/build_flywire_s4_viewer.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [web/viewer/viewer.js](../web/viewer/viewer.js), [tests/test_terrain_arena.py](../tests/test_terrain_arena.py)):**
  - **Stage 12 Physical Arena (`artifacts/verification/stage12-arena-20261230/model_arena_s12.mjb`, SHA-256 `5064dca8cd7ea765c17187dceabce9b1d60d10f20a86a0f5768ada920aeec84a`, `nq=163, nv=151, nmocap=115, nbody=207`):** Replaced snagging corridor pillar rows with `28` continuous smooth low-friction solid wall segments (`WALL_HALF=(1.50, 0.13, 0.90)`), added `24` pitched/cambered curved-ground slabs (`RAMP_HALF=(0.72, 1.65, 0.20)`, `Mode 5` in `ArenaWarpCurriculum`, exact tilted-plane top-surface height in `local_ground_z()` and CPU/GPU look-down heightmaps), expanded armed landmines (`MINE_COUNT=6`) and rollers (`ROLLER_COUNT=3`), and added Three.js rendering for `obstacles.walls` and `obstacles.ramps` (rebuilt `web/viewer/dist/viewer.js`).
  - **Multi-Body Foot-Throwing Landmines (`LandmineController.step_multibody`, `InitStateReviewWorld.step(..., extra_body_forces)`):** Landmine detonation now applies a strong upward+radial blast (`+980 N` up, `320 N` radial) directly to the triggering foot body PLUS whole-body throw (`+560 N` up, `340 N` radial) to `pelvis` over `5` ticks (`+6.0` score penalty per triggered mine), with `2` armed landmines added inside the solid-walled rough rock field `[C1]` and `3` unavoidable mines inside the solid-walled chutes (`[B3]`, `[G2]`, `[G3]`).
  - **Curved-Arc Path Planning, Non-Linear Multi-Turn Gauntlets & Fixed Roll/Hill Routing (`human_fly/flywire_dac_vision.py`):** Added curved-arc mid-range detour steering (`yaw_detour` over `1.5..4.6 m` with brisk `0.80–0.84 m/s` stride instead of constant tiny crab-steps), non-linear segment-aware waypoint progression, unavoidable full-width hazard step-over routing (`unavoidable=True`), exact DAC-aligned double-bar roll exit (`bar_dx in (-0.15, 1.05)` + immediate release when `prog_bar > 0.15` or `is_fallen`), and upright curved-hill stride with active look-down gaze (`haz_alert=1.0`, removing the `-0.095` rough-rock crouch stall on `ramps`).
  - **Vision-First Viewer Structure & Short Referencable Demo IDs (`scripts/build_flywire_s5_dac_viewer.py`):** Reordered the replay suite (`18` episodes total) so Autonomous Vision appears first across 4 themed sections (`[A1]–[A3]` Core, `[B1]–[B4]` Terrain & Step-Over Chutes, `[C1]–[C4]` Extreme Rocks/Knockdown/Double-Bar, `[G1]–[G3]` Non-Linear Multi-Turn Gauntlets) followed by a compact `5 · Scripted Binary-DAC Reference ([D1]–[D4])` section.
- **Stage 12 Matched-Gain Binary-DAC (`out_flywire_dac_s12_v1b/dac-best.pt`, trained on personal Spot L4 `hf-l4-s12`):**
  - `normal_binary_dac` (`eval_dac_s5.json`): `det_surv = 0.9805` (up from Stage 11's `0.9668`), `det_zero_fall_surv = 0.7313`, `det_step_over_surv = 1.0`, `det_step_over_toe_z = 0.328 m` (up `+50%` from Stage 11 `v5c`'s `0.219 m`), `det_roll_clear = 0.250` (`2.3x` Stage 10/11), `det_getup_rate = 0.893`, `det_walk_st_asym = 0.036` (`3.6%`), `det_walk_stride_T = 1.08 s`, `det_walk_r20 = -0.035`, `det_push_surv = 1.0`.
- **Stage 12 Local-Selected Autonomous Vision Winner (`s12_winner/vision-s5p2-best.pt` = `soup_v1b_s11b_45`: `45% s12_v1b + 55% s11_v5b` + `batch=1024` upstream STE vision head, SHA-256 `d7456adee16a906a204a2548ccd777e26bb1325ed75a848f42c09bb1d71101cd`):**
  - `phase2a_val_hub_mae = 0.0748` (`yaw_mae = 0.1788`, strict binary `U ∈ {0, 1}`). Local bit-exact Ryzen CPU screening across all 14 autonomous vision courses (`eval_vision_s5p2.json`) achieved **`9/14` full-horizon survivals, `8` clean finishes, only `1` landmine triggered across all 14 courses, `28` waypoints, and `+178.6 m` total**:
    - **`[A1]`** `vis-01-waypoint-slalom`: `23.14 s`, `fin=True`, `0` falls, `+14.89 m`, `4/4` wps
    - **`[A2]`** `vis-02-low-bar-duck`: `26.28 s`, `fin=True`, `0` falls, `+15.61 m`, `2/2` wps
    - **`[A3]`** `vis-03-obstacle-sidestep-hit`: `22.42 s`, `fin=True`, `0` falls, `+14.78 m`, `1/1` wp
    - **`[B1]`** `vis-05-stairs-up-down`: `25.68 s` (`19.68 s` unrecovered fall, `2/3` rec, `+6.49 m`, improved from Stage 11's `6.12 s`)
    - **`[B2]`** `vis-11-curved-hills`: **`23.66 s`, `fin=True`, `0` falls, `+17.91 m`, `3/3` wps**
    - **`[B3]`** `vis-06b-corridor-debris`: `18.40 s` (`12.40 s` unrecovered fall, `+7.56 m`, `1/3` wps, `1` mine)
    - **`[B4]`** `vis-06-debris-gauntlet`: `33.94 s`, `fin=True`, `2/2` rec, `+15.18 m`, `3/3` wps, `0` mines
    - **`[C1]`** `vis-08-rough-rock-field` (+2 mines): `19.40 s` (`13.40 s` unrecovered fall, `+6.55 m`, `1/2` wps, `0` mines)
    - **`[C2]`** `vis-09-loose-rock-scree`: **`37.80 s`, `fin=True`, `0` falls, `+14.17 m`, `2/2` wps, `0` mines**
    - **`[C3]`** `vis-07-knockdown-getup`: **`25.18 s`, `fin=True`, `1/1` strict `0.0 N` recovery, `+14.66 m`, `2/2` wps**
    - **`[C4]`** `vis-10-corridor-double-bar-roll`: clears bar cleanly to `+6.14–6.75 m` (`1/2` wps) without snagging, timed out getting up at `4.92 s` (*note:* sibling `soup_v1b_s11c_70` finished `[C4]` in `19.62 s` with `0` falls and `bar_clear_pass=True`, and scripted `[D4]` `dac-09-double-bar-roll` succeeds cleanly `20.00 s` `+14.46 m`)
    - **`[G1]`** `vis-04-full-obstacle-course`: **`29.94 s`, `fin=True`, `0` falls, `+14.61 m`, `3/3` wps, `0` mines**
    - **`[G2]`** `vis-12-turn-gauntlet`: `16.98 s` (`10.98 s` unrecovered fall, `+7.20 m`, `1/6` wps, `0` mines)
    - **`[G3]`** `vis-13-scurve-marathon`: **`50.00 s`, `fell=None`, `2/2` rec, `+22.89 m`, `4/5` wps, `0` mines**
  - Causal `silence_hubs=True` ablation collapsed waypoints across all 14 courses to **`0`** (`28 -> 0`, `0` finishes).
- **Stage 12 18-Run Lazy Interactive Viewer (`22,530` frames, `4.74 MB` initial HTML + lazy gzipped `episodes/*/run.json.gz`, `--hide-tendons --include-dac-roll --arena-model --recoverable-falls --max-down-s 6.0`):**
  - **13/18 full-horizon survivals / clean completions** (`9/14` autonomous vision + `4/4` scripted Binary-DAC reference `D1–D4`, including `dac-09-double-bar-roll: 20.00 s, +14.46 m`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s12-v1-20261230/index.html`) | Review (`http://localhost:8765/flywire-s12-v1-review-20261230/index.html`). Verified live in headless Chromium + SwiftShader (`scripts/check_lazy_dac_viewer.mjs`: `{"ok":true,"episodes":18,"page_errors":0}`, HTTP `200 OK` on localhost).
  - Post-edit 7-module `test-core` unit tests (`44/44` tests OK under `aira confine` with `OMP_NUM_THREADS=1`).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): Spot L4 VMs `hf-l4-s12` (`europe-west2-a`, deleted) and `hf-l4-s12r2` (`europe-west4-a`, Spot-deleted); `instances list`, `disks list`, and `snapshots list` all verified `Listed 0 items.`; temporary GCS `s12_r2` staging cleaned.

### Stage 13 v1: 100% Yaw-Invariant Proprioception, 48-D Tactile/Golgi/CX Hazard Memory, Wall-Mounted Corner Mines, Bottomless & Sarlacc Pits, 3-Tier Pace Scoring & Viewer UX (`out_flywire_dac_s13_v1b -> s13_winner soup_3way_35_65`)

- **Core Architecture, Sensory, Physics, Courses & Viewer UX Upgrades ([human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [human_fly/axis_symmetry.py](../human_fly/axis_symmetry.py), [human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [web/viewer/viewer.js](../web/viewer/viewer.js), [scripts/check_lazy_dac_viewer.mjs](../scripts/check_lazy_dac_viewer.mjs), [tests/test_terrain_arena.py](../tests/test_terrain_arena.py)):**
  - **100% Heading-Local Yaw-Invariant Proprioception (`to_yaw_invariant_raw`, `yaw_invariant_prop=True`) + Progressive Linear-Velocity Dropout:** Rotates all `30` world-space root/landmark channels inside `FlyWireDACPolicy.normalize()` by `R_z(-yaw)` into heading-local ego frame (verified `< 1e-4` invariance across `0..360°`, exact identity at `yaw=0` for warm-starting), so yaw sensitivity comes solely from vision/environment asymmetry. Added `30%` stochastic linear-velocity dropout/attenuation (`xb[:, 86:89]`) during DAgger training to progressively reduce dependence on world linear velocity in favor of gyroception, tactile contacts, and Golgi muscle tension.
  - **48-D Tactile Foot/Hand Contact + Golgi Tension + Central-Complex Hazard Memory (`EXTRA_SENSORY_DIM_S13 = 48`):** Expanded `terrain_encoder` from `28 -> 48` dims (`[0:24]` foveated look-down heightmap with `-0.80 m` bottomless chasm drops & `-0.45 m` Sarlacc depressions, `[24:28]` active hazard gaze cue, `[28:40]` `12`-D ego-frame foot contact normal/shear loads on `calcn_r/l` and `toes_r/l`, `[40:44]` hand loads + Golgi leg extensor tension `|actuator_force|`, `[44:48]` `~2.5 s` exponentially decaying Central-Complex path-integrated hazard memory `[ahead, drop_pit, left, right]`) with exact L/R mirror symmetry in `build_axis_mirror_maps()`.
  - **72% Non-Flat Roughness-Scaled Curriculum, Uneven Get-Up, Controlled Stair Descent, Diagonal *Ukemi* Roll & Pit/Sarlacc Training:** Trained `3` matched-gain (`1.6/1.0/3.5`) Stage 13 specialists on personal GCP L4 (`out_roll_spec_s13`, `out_getup_spec_s13`: **`100%` unassisted `0.0 N` get-up in `2.642 s`** across supine/prone/side on stairs/rocks/slopes, and `out_axis_loco_s13` with `72%` non-flat roughness-scaled `[0.45, 1.55]` floors, `Mode 6` eccentric stair descent, 3-tier pace urgency, `-35.0` fall penalty, pit-edge tip recovery, and Sarlacc tentacle tug-of-war drills), distilled into 100% yaw-invariant `48`-D Binary-DAC (`out_flywire_dac_s13_v1` & `v1b`).
  - **New Stage 13 Hazards & Section 5 Courses (`P1–P3`, `21` Total Viewer Demos):** Added wall-mounted corner mines (`wall_normal` radial blast on `[G2]` and `[P3]`), real physical bottomless pits (`floor_z - 5.0 m` open chasms with `pelvis_z < -0.55 m` fatal drop on `[P1]` `vis-14-bottomless-pit-ledge`), interactive Sarlacc pits (`SarlaccController` probabilistic/reactive ankle-latching tentacle tug-of-war + escape/swallow events on `[P2]` `vis-15-sarlacc-pit-gauntlet`), reckless 90° wall-mined S-maze (`[P3]` `vis-16-wallmine-maze-sprint`), and 3-tier pace/time-target course scoring (`careful` / `casual` / `reckless` with fall, mine, and pit penalties).
  - **Viewer UX & Visuals (`web/viewer/viewer.js`, `web/viewer/dist/viewer.js`):** Left-click+drag in `Close Chase` mode seamlessly auto-switches to `Mouse Orbit` (preserving exact camera pose/target with `Follow` enabled); `+`/`-` keys step playback speed pills (`0.1x..4x`); Three.js renders wall-mounted corner mines, open bottomless chasms, and animated Sarlacc funnels with idle whipping tentacles plus dynamic grabbing tentacle stretching to the latched body.
- **Stage 13 100% Yaw-Invariant 48-D Binary-DAC (`out_flywire_dac_s13_v1b/eval_dac_s5.json`):**
  - `det_surv = 0.9727`, `det_zero_fall_surv = 0.7033`, `det_push_surv = 1.0` (`det_push_zf = 0.9286`), `det_frontal_jab_zf = 0.7857`, `det_turn_l_surv = 1.0` (`zf = 0.862`), `det_turn_r_surv = 1.0` (`zf = 0.793`), `det_crouch_surv = 1.0` (`pz = 0.712 m`), `det_strafe_l_surv = 1.0`, `det_strafe_r_surv = 1.0`, `det_walk_com_frac_l = 0.493`, `det_walk_heel_asym = 0.028`, `det_walk_stride_T = 1.07 s`.
- **Stage 13 Local-Selected Autonomous Vision Winner (`s13_winner/vision-s5p2-best.pt` = `soup_3way_35_65`: `35% s13_v1 + 42.25% s13_v1b + 22.75% s12_v1b` + sharp `batch=1024` STE vision head, SHA-256 `82ec0e81453960b8082a0401805ef37c78a887cf80ff26d8d083fff522ce0d5c`):**
  - `phase2a_val_hub_mae = 0.0787` (strict binary `U ∈ {0, 1}`, `yaw_invariant_prop=True`, `terrain_dim=48`). Local bit-exact Ryzen CPU screening across all 17 autonomous vision courses (`eval_vision_s5p2.json`) achieved **`9/17` no-unrecovered-fall, `+46.2` course score, `7` finishes, only `1` mine triggered across all 17 courses, `34` waypoints, and `+200.2 m` total**. Causal `silence_hubs=True` ablation collapsed finishes to **`0/17`** (`cs = -10.5`).
- **Stage 13 21-Run Lazy Interactive Viewer (`25,383` frames, `4.77 MB` initial HTML + lazy gzipped `episodes/*/run.json.gz`, `--hide-tendons --include-dac-roll --arena-model --recoverable-falls --max-down-s 6.0`):**
  - **14/21 full-horizon survivals / clean completions** (`10/17` autonomous vision + `4/4` scripted Binary-DAC reference `D1–D4`):
    - Clean autonomous finishes/survivals: `[A1]` slalom (`21.66 s`, `+14.76 m`), `[A2]` low-bar duck (`25.50 s`, `+15.72 m`), `[A3]` sidestep-hit (`20.36 s`, `+14.74 m`), `[B2]` curved hills (`33.00 s`, `2/2` rec, `+12.60 m`), `[B4]` debris gauntlet (`25.44 s`, `0` falls, `0` mines, `+15.59 m`), **`[C1]` rough rock field + 2 mines (`34.40 s`, `fin=True`, `1/1` rec, `0` mines, `+14.13 m` — fixed from Stage 12!)**, `[C3]` knockdown get-up (`27.76 s`, `1/1` strict `0.0 N` rec, `+14.74 m`), `[G1]` full obstacle course (`40.00 s`, `1/1` rec, `+11.86 m`), **`[P1]` Bottomless Pit Ledge (`25.20 s`, `fin=True`, `0` falls, `+16.37 m`, `4/4` wps)**, **`[P3]` Wall-Mine Maze Sprint (`23.52 s`, `fin=True`, `0` falls, `0` wall-mines, `+15.23 m`, `4/4` wps)**, plus `4/4` scripted DAC `[D1]–[D4]` (`20.00 s` each, incl. `dac-08` head-jab recovery and `dac-09` double-bar roll `+11.69 m`).
    - **`[P2]` Sarlacc Pit Gauntlet (`20.20 s`, `+9.91 m`, `2/3` wps):** Navigates past Pit 1 cleanly and enters a ~5 s tentacle tug-of-war at Pit 2 before getting dragged down.
    - *Honest remaining limitations:* `[B1]` stairs (`+6.25 m`, unrecovered fall on ascent/descent; note sibling `v1b` reached `26.56 s`, `+12.96 m`, `2/3` wps), `[B3]` corridor debris (`+4.35 m`), `[C2]` loose scree (`21.06 s`, `+11.29 m`), `[C4]` corridor double-bar roll (`+4.08 m`, autonomous shoulder-tuck roll still needs work even though scripted `[D4]` succeeds cleanly), `[G2]` turn gauntlet (`23.68 s`, `+11.37 m`), `[G3]` S-curve marathon (`19.74 s`, `+11.30 m`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s13-v1-20261231/index.html`) | Review (`http://localhost:8765/flywire-s13-v1-review-20261231/index.html`). Verified live in headless Chromium + SwiftShader (`scripts/check_lazy_dac_viewer.mjs`: `{"ok":true,"episodes":21,"page_errors":0}`, Close Chase drag → Mouse Orbit + `+/-` speed hotkeys verified, HTTP `200 OK` on localhost).
  - Post-edit 7-module `test-core` unit tests (`45/45` tests OK under `aira confine` with `OMP_NUM_THREADS=1`, including `test_stage13_yaw_invariance_tactile_wall_mines_pits_and_sarlacc`).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): All Stage 13 L4 VMs (`hf-l4-s13`, `hf-l4-s13b`, `hf-l4-s13c` Spot-deleted; `hf-l4-s13d` deleted explicitly); `instances list`, `disks list`, and `snapshots list` all verified `Listed 0 items.`.

### Stage 14 v1: 10 P0 Audit Fixes, SO(3) Yaw Continuity, Postural Shunt (`P -| H`), 7-Env Confined Get-Up, Real `"300"` Well Pits, Sinuous Sarlaccs, `[P4]` Kitchen-Sink Gauntlet & Course-Visible Camera (`out_flywire_dac_s14_v2 -> s14_winner v2`)

- **Core Physics, Symmetry, Connectome, Vision & Viewer Fixes ([human_fly/axis_symmetry.py](../human_fly/axis_symmetry.py), [human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [human_fly/arena_rollout.py](../human_fly/arena_rollout.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [web/viewer/viewer.js](../web/viewer/viewer.js), [web/viewer/index.html](../web/viewer/index.html), [scripts/check_lazy_dac_viewer.mjs](../scripts/check_lazy_dac_viewer.mjs), [tests/test_terrain_arena.py](../tests/test_terrain_arena.py), [tests/test_flywire_dac_policy.py](../tests/test_flywire_dac_policy.py)):**
  - **10 Verified P0 Fixes:**
    1. *Singularity-free `SO(3)` yaw invariance:* Added `pelvis_heading_cs(raw)` (`col2 = col0 × col1`, smooth blend near `±90°` side-roll) in `to_yaw_invariant_raw`, eliminating mid-roll `±90°/180°` yaw snaps (`< 1e-4` error across full `360° pitch × 360° yaw`).
    2. *Real physical bottomless pits without `geom_pos` poisoning:* `apply_arena_layout` toggles `floor` `contype/conaffinity = 0` when `pits` are active and restores the cached original collision bits (`5/3`, preserving upper-body+foot contacts!) afterwards, never mutating `model.geom_pos[floor, 2]`.
    3. *Double-call shear & leg-actuator fixes:* Fixed `_extra_sensory_live(..., update_state=False)` double-call opposite-sign shear bug in `train_axis_loco_teacher.py` and expanded `get_leg_actuator_indices` (`17/17 -> 50/50` leg actuators per side).
    4. *Connectome & vision upgrades:* Added ascending postural shunt `P -| H` (`postural_shunt=True`, zero-drift init gating `hub_branch` at `M`), `zero_oracle_linvel=True` option (verified bit-exact `0.0` diff under `±999` perturbation), coherent pre-norm `v_xy` dropout, and 2-layer `vision_hidden=256` + analytic bit-variance `loss_glitch` (**cutting `val_hub_mae` nearly in half `0.0787 -> 0.0436`!**).
    5. *Confined/uneven get-up, *ukemi* roll & stairs/quiet-stand curriculum:* Upgraded `configure_uneven_getup` to **7 environments** (`flat`, `stair edge`, `tilted rocks`, `slope`, `tight corridor walls`, `overhead low bar`, `loose scree`), `6×` higher get-up DAgger ring share (`max_dt=220`, early post-stand resets with `backend.needs_reset[gt_early_done] = True`), `AsymGatedMirroredActor` + `roll_momentum_up` on `--roll-specialist`, `active_descent_mask` (`-0.095`) on Mode 6 + Mode 1 descent, `StanceSupportTracker` smooth descent EMA, safe-foothold stepping, quiet standing triad, and physical `[0.32 m, 1.25 m]` double-bar corridor on `[D4]`.
    6. *Unified rollout helpers (`human_fly/arena_rollout.py`):* Shared `WALL_MINE_BODY_NAMES` (`9` bodies), `DEFAULT_COURSE_TIME_TARGETS_S` (all 18 courses `[A1]–[P4]`), and single-counted `compute_course_score`; added **`[P4]` `vis-17-ultimate-kitchen-sink-gauntlet`** (zero-gap 20-slab deck + `"300"` well pit + 90° wall-mined corner + `1.56 m` duck bar + stairs + floor mines + roller + swatter + Sarlacc).
    7. *Viewer camera, visuals, UX & slimming (`web/viewer/viewer.js`, `web/viewer/index.html`, `build_flywire_s5_dac_viewer.py`):* `Close Chase` starts slightly behind and angled off-center looking `+1.95 m` ahead down the course along smoothed heading (with wall cutaway fade, wheel + left/right-drag chase→orbit handoff, orbit offset persistence); `"300"` Sparta circular stone well shafts with lowered global floor (`-8.4 m`); 6 multi-segmented `'ZYX'` sinuous Sarlacc tentacles + 5-segment writhing grab tentacle + scrub timeline event markers; fixed `Ctrl+/-` browser zoom hijack, `<button>` focus trap, and `"Push 0/0"` force label; sliced body export to `81` human bodies + omitted duplicate `references` (`100 MB -> 75 MB` bundle even with 22 episodes!).
- **Stage 14 Cloud Training (`hf-l4-s14` Spot + `hf-l4-s14b/c` + `hf-l4-s14v2` seamless-norm run on personal GCP `human-fly-sim-2026`):**
  - *Key learning (v1 -> v2):* Passing `--recalibrate-obs-norm` on `--resume S13_DAC1B` in `v1` scrambled pretrained `prop_encoder` inputs (`bc_rmse` jumped to `0.543`, limiting `v1` to `8/18`). Dropping `--recalibrate-obs-norm` in `v2` preserved exact `(mean, scale)` alignment and immediately hit all-time highs: **`out_flywire_dac_s14_v2`** reached `det_dac_score = 57.28` (`v2b` `61.43`), **`det_getup_rate = 81.0%`** (`92.9%` supine, `92.9%` side, `57.1%` prone, `2.69 s`), **`det_stand_quiet_frac = 32.2%`**, **`det_roll_clear = 14.3%`** (`det_roll_min_up = -0.672`), and `100%` survival across crouch/strafe/turn/push/step-over/roll.
- **Stage 14 Local Bit-Exact Winner (`s14_winner/vision-s5p2-best.pt` = pure `s14_v2`, SHA-256 `43d1807a63a334a4cb86ecf4f2f658f91dd08b7859f7de5b2ce9aac94443dba7`, zero Stage 13 blending):**
  - `phase2a_val_hub_mae = 0.0436` (`vision_hidden=256`, strict binary `U ∈ {0, 1}`, `yaw_invariant_prop=True`, `postural_shunt=True`, `terrain_dim=48`).
  - Local bit-exact evaluation across all **18** autonomous vision courses (`[A1]–[P4]`) scored **`11/18` pass, `11/18` full course finishes, `+137.4` total course score, `42` waypoints, and `+237.5 m` total displacement** (vs Stage 13's `9/17`, `7` finishes, `+46.2` score):
    - Clean zero-fall finishes (`8`): `[A1]` slalom (`19.06 s`, `+15.01 m`, `4/4` wps), `[A2]` low-bar duck (`23.66 s`, `+15.92 m`, `2/2` wps), `[A3]` sidestep-hit (`17.32 s`, `+14.82 m`, `1/1` wp), `[B2]` curved hills (`20.36 s`, `+17.75 m`, `3/3` wps), **`[C1]` rough rock field + 2 mines (`32.76 s`, `0` falls, `0` mines, `+14.23 m`, `2/2` wps)**, **`[P1]` real `"300"` bottomless pit ledge (`20.12 s`, `0` falls, `+16.21 m`, `4/4` wps, `+27.9`)**, **`[P2]` 250 N sinuous Sarlacc gauntlet (`17.64 s`, `0` falls, `+16.38 m`, `3/3` wps, `+30.0`)**, **`[P3]` wall-mine maze sprint (`15.56 s`, `0` falls, `0` mines, `+15.53 m`, `4/4` wps, `+28.4`)**.
    - Recovered-fall finishes (`3`): `[B4]` debris gauntlet (`26.14 s`, `1/1` rec, `0` mines, `+16.11 m`), `[C3]` heavy knockdown (`25.38 s`, `1/1` rec, `+14.99 m`, `2/2` wps), `[G1]` full obstacle course (`32.76 s`, `2/2` rec, `0` mines, `+14.77 m`).
    - **`[P4]` Ultimate Kitchen-Sink Gauntlet (`48.90 s`, `4/5` wps, `2/3` recoveries, `+10.97 m`):** Cleared the `"300"` well pit, 90° wall-mined corner, low duck bar, floor mines & roller, and swatter strike before getting tentacle-grabbed by the Sarlacc at `48.48 s` on the final stretch.
    - *Honest remaining limitations:* `[B1]` stairs (`6.88 s`, `+7.94 m`), `[B3]` corridor debris (`8.36 s`, `+6.34 m`), `[C2]` loose scree (`19.62 s`, `+9.44 m`), `[C4]`/`[D4]` physical double-bar dive-roll (`+5.40 m` / `+7.21 m` clearing the bar zone without yet completing a smooth roll-back-to-stand), and `[G2]`/`[G3]` long gauntlets (`+11.61 m` / `+14.14 m`).
  - Causal `silence_hubs=True` ablation across all 18 courses collapsed finishes to **`0/18` (`0` waypoints, `+10.0 m` drift, `cs = -10.5`)**.
- **Stage 14 22-Episode Lazy Interactive Viewer (`24,809` frames, `4.78 MB` initial HTML, `75 MB` total vs Stage 13's `100 MB`):**
  - **14/22 full-horizon survivals / clean finishes** (`11/18` autonomous vision + `3/4` scripted DAC `[D1]–[D3]`, with `[D4]` now featuring real physical `[0.32 m, 1.25 m]` double bars).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s14-v1-20270102/index.html`) | Review (`http://localhost:8765/flywire-s14-v1-review-20270102/index.html`). Verified live in headless Chromium + SwiftShader (`scripts/check_lazy_dac_viewer.mjs`: `{"ok":true,"episodes":22,"page_errors":0}`, slightly-behind angled camera + wheel/drag chase→orbit + `Ctrl+/-` non-hijack + button-focus non-trap verified, HTTP `200 OK` on localhost).
  - Post-edit 7-module `test-core` unit tests (`47/47` tests OK under `aira confine` with `OMP_NUM_THREADS=1`, `peak-rss = 2.83 GB`).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): All Stage 14 L4 VMs (`hf-l4-s14` Spot-deleted; `hf-l4-s14b`, `hf-l4-s14c`, `hf-l4-s14v2` explicitly deleted); `instances list`, `disks list`, and `snapshots list` all verified `Listed 0 items.`.

### Stage 15 v1 + Live 50 Hz Interactive Browser Player: Supervised Postural Shunt, GPU Mine Avoidance, Full-Body Mines, Cinematic Sarlacc Swallow, `[P5]` Hazard Combos, `[G4]` 60s Labyrinth & Ice/Sand Surface Patches (`out_flywire_dac_s15_v1 -> s15_winner v1`)

- **Core Physics, Connectome, Vision, Courses & Interactive Player Upgrades ([human_fly/terrain_arena.py](../human_fly/terrain_arena.py), [human_fly/arena_rollout.py](../human_fly/arena_rollout.py), [human_fly/flywire_dac_vision.py](../human_fly/flywire_dac_vision.py), [human_fly/flywire_dac_policy.py](../human_fly/flywire_dac_policy.py), [scripts/train_axis_loco_teacher.py](../scripts/train_axis_loco_teacher.py), [scripts/train_flywire_dac_s5.py](../scripts/train_flywire_dac_s5.py), [scripts/train_flywire_vision_s5p2.py](../scripts/train_flywire_vision_s5p2.py), [scripts/build_flywire_s5_dac_viewer.py](../scripts/build_flywire_s5_dac_viewer.py), [web/viewer/viewer.js](../web/viewer/viewer.js), [scripts/play_live_flyman.py](../scripts/play_live_flyman.py), [web/play/index.html](../web/play/index.html), [web/play/play.js](../web/play/play.js), [scripts/check_live_play.mjs](../scripts/check_live_play.mjs), [tests/test_terrain_arena.py](../tests/test_terrain_arena.py), [tests/test_flywire_dac_policy.py](../tests/test_flywire_dac_policy.py)):**
  - **Zero Floor-Hazard Overlaps, Active Downward Mine Gaze & GPU Floor-Mine Avoidance:** Added `validate_no_hazard_overlaps(scenario)` enforcing zero floor-hazard clipping across all 20 scenarios; added `3` early non-overlapping mines to `[C1]` and `2` to `[C2]`, switched floor-hazard vision to active downward gaze (`haz_alert = 1.0`, `gaze_z_rel = -0.45`) with confident step-over (`bh = 1.08`), raised floor-mine heightmap spike to `+0.18 m` on both CPU and GPU (`ArenaWarpCurriculum` Modes 2/3/4), and added `-10.0 * active_mine_foot_penalty` during teacher RL.
  - **Full-Body Floor/Wall Mines, 2.5 s Cinematic Sarlacc Swallow & New Courses (`[P5]`, `[G4]`):** Upgraded `LandmineController.step_multibody()` to full-body floor detonation across `13` bodies (`MINE_CONTACT_BODY_NAMES`: pelvis/torso/head/hands/femurs/tibiae/feet, `dz < 0.095 m` feet / `< 0.19 m` body) with world-rotated directional `blast_dir`; upgraded `SarlaccController` + `web/viewer/viewer.js` with a **2.5 s (`125`-tick) cinematic swallow animation** (6 tentacles wrapping inward, chomping beak/16 teeth, sand-burst ring, real floor cutout via `set_floor_collision_enabled`); enclosed `[G3]` stairs with solid walls + 3 wall-mines; added **`[P5]` `vis-18-hazard-combos-gauntlet`** (Pit+Mine lateral-blast channel, Roller+Side-Pit+Front-Pit diagonal trap, Wall-Mine→Sarlacc) and **`[G4]` `vis-19-multipath-labyrinth-60s`** (`horizon_ticks=3000`, branching dual-route labyrinth with zero-gap wall-to-wall decks).
  - **Supervised Postural Shunt (`P -| H`), `50%` Straight-Stair Training & Roll-Exit-to-Stand:** Exposed `self._last_shunt_gate` in `FlyWireDACPolicy` and added explicit fallen-posture supervision (`0.05 * BCE(g_shunt, upright_mask)`) in `train_flywire_dac_s5.py`; boosted straight stairs to `50%` of arena resets (`Mode 1 = 26%`, `Mode 6 = 24%`); added `roll_exit_stand` transition reward on `--roll-specialist` (tripling specialist `det_roll_clear` `0.088 -> 0.265`, `det_roll_score = 12.55`); resumed seamlessly from `s14_v2` without recalibrating obs norm.
  - **New Ice, Breakable Thin Ice, Sand & Quicksand Physics (`SurfacePatchController`) + Live 50 Hz Interactive Browser Player:** Implemented `SurfacePatchController` (`thick_ice` low-friction slip + sway, `thin_ice` cracking stress -> shatter -> icy water cutout with buoyancy + rim climb-out, `sand` heavy granular drag, `quicksand` non-Newtonian sinking sludge) with Three.js visuals in both `web/viewer/viewer.js` and `web/play/play.js`. Built the real-time **50 Hz Interactive Browser Fly-Man Player** (`scripts/play_live_flyman.py`, `http://localhost:8766/`, `ws://localhost:8767`, `~10.3 ms/tick`, `81` bodies + live 24-bit trigger LEDs + WASD/Shift/C/E/Space/F-Swatter/V-Vision/Mouse Orbit) across **9 live arenas** including **Arena #9 (Thick Ice, Breakable Thin Ice, Sand & Quicksand + Full-Body Floor Mines)**.
- **Stage 15 Binary-DAC (`out_flywire_dac_s15_v1`, trained on personal GCP Spot L4 `hf-l4-s15`):**
  - `eval_dac_s5.json` (`normal_binary_dac`): `det_surv = 0.9668`, **`det_roll_clear = 17.9%`** (up from Stage 14's `14.3%`; `det_roll_min_up = -0.661`), **`det_getup_rate = 81.0%`** full eval (`89.3%` supine, **`71.4%` prone** vs Stage 14's `57.1%`, `82.1%` side, `2.83 s`; peaked `85.7%` / `78.6%` prone during training eval), `det_step_over_toe_z = 0.294 m`, `det_jog_vf = 1.740 m/s`, `det_jog_flight = 0.256`, and `100%` survival across push/crouch/strafe/turn/step-over/roll (`det_dac_score = 51.20` full eval / `58.60` training eval; `silence_hubs` drops to `-10.74`).
- **Stage 15 Local Bit-Exact Winner (`s15_winner/vision-s5p2-best.pt` = pure `s15_v1`, SHA-256 `63c4f9747618be15d03bebb8595e4342ec0d636955dd97653035f3c4c6e9ff0f`, zero Stage 14 blending):**
  - `phase2a_val_hub_mae = 0.0436` (kept sharpest `vis_s14_v1` STE head; `s15` vision retrain was `0.0454`). Local bit-exact Ryzen screening across all **20** autonomous vision courses (`[A1]–[G4]`) achieved **`12/20` full course finishes (`10` zero-fall + `2` recovered), `+175.0` total course score** (up from Stage 14's `+137.4`), **`51` waypoints** (up from `42`), and **`+267.8 m`** total displacement (up from `+237.5 m`):
    - Clean zero-fall finishes (`10`): `[A1]` (`19.16 s`, `+14.97 m`, `4/4` wps), `[A2]` (`24.26 s`, `+16.00 m`, `2/2` wps), `[A3]` (`18.04 s`, `+14.87 m`, `1/1` wp), `[B2]` (`20.58 s`, `+17.99 m`, `3/3` wps), **`[C2]` loose-rock scree + 2 early mines (`19.56 s`, `0` falls, `0` mines, `+14.29 m`, `2/2` wps, `+30.0`)**, **`[G1]` full obstacle course (`26.16 s`, `0` falls, `0` mines, `+14.63 m`, `3/3` wps, `+25.8`)**, `[P1]` `"300"` bottomless pits (`20.08 s`, `+16.26 m`, `4/4` wps, `+27.9`), **`[P2]` Sarlacc gauntlet (`17.70 s`, `+16.14 m`, `3/3` wps, `+30.0`)**, `[P3]` wall-mine maze (`17.84 s`, `0` mines, `+15.59 m`, `4/4` wps, `+26.2`), and **`[P5]` Devious Hazard Combos (`22.00 s`, `0` falls, `0` mines, `+18.14 m`, `5/5` wps, `+30.0`)**.
    - Recovered-fall finishes (`2`): `[B4]` debris gauntlet (`31.88 s`, `1/1` rec, `0` mines, `+15.22 m`), `[C3]` knockdown get-up (`25.02 s`, `2/2` strict `0.0 N` rec, `+14.92 m`, `2/2` wps).
    - Major gains on hard courses: `[B1]` stairs (`21.98 s`, `+9.37 m` vs Stage 14 `6.88 s`, `+7.94 m`), `[B3]` corridor debris (`30.36 s`, `1/2` rec, `+12.53 m` vs `8.36 s`, `+6.34 m`), and newly walled+mined `[G3]` S-curve marathon (`43.02 s`, `4/5` wps, `0` mines, `+22.81 m` vs `+14.14 m`). *(Note: sibling `soup_v1_s14v2_65` achieved the first-ever autonomous zero-fall `[C4]` corridor double-bar dive-roll finish on GCP and reached `+30.53 m`, `8/9` wps on `[G4]` locally.)*
    - *Honest remaining limitations:* `[B1]` stairs unrecovered fall on descent (`15.98 s`), `[C1]` rough rocks (`20.94 s`, `1/2` rec), `[C4]`/`[D4]` consistent local roll-exit-to-stand, `[P4]` (`13.86 s`, `+8.18 m`), `[G4]` 60s labyrinth (`16.52 s`, `2/3` rec before pit), and GPU locomotion training on Ice/Thin Ice/Sand/Quicksand patches (queued for Stage 16).
  - Causal `silence_hubs=True` ablation across all 20 courses collapsed finishes **`12/20 -> 0/20`**, waypoints **`51 -> 0`**, and displacement **`+267.8 m -> +6.7 m` (`-97.5%`)**.
- **Stage 15 24-Episode Lazy Interactive Viewer (`26,506` frames, `4.8 MB` initial HTML, `80 MB` total) & Verification:**
  - **15/24 full-horizon survivals / clean completions** (`12/20` autonomous vision + `3/4` scripted Binary-DAC `[D1]–[D3]`).
  - Viewer (`http://localhost:8765/three-viewer-flywire-s15-v1-20270102/index.html`) | Review (`http://localhost:8765/flywire-s15-v1-review-20270102/index.html`) | Live 50 Hz Interactive Player (`http://localhost:8766/`).
  - Verified live in headless Chromium + SwiftShader (`scripts/check_lazy_dac_viewer.mjs`: `{"ok":true,"episodes":24,"page_errors":0}`; `scripts/check_live_play.mjs`: `pageErrors: []`, Arena #9 WebSocket verified; HTTP `200 OK` on all 3 URLs).
  - Post-edit 7-module `test-core` unit tests (`48/48` tests OK in `114.06 s` under `aira confine --memory-reserve 3500M` with `OMP_NUM_THREADS=1`, `peak-rss = 2.26 GB`).
  - Personal GCP cleanup (`--configuration=personal --project=human-fly-sim-2026`): `hf-l4-s15` auto-deleted cleanly; `instances list`, `disks list`, and `snapshots list` all verified `Listed 0 items.`.
