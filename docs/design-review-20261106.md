# Design review and change of direction — 6 November 2026

The supplied Sonnet review correctly identifies a stalled experimental strategy.
We have not delivered a robust phase-free muscle controller. Predictor accuracy
improvements have not produced a new controller. Further predictor variants are
stopped; the residual fit never entered production. Its completed engineering
checks and all earlier failed results are preserved.

## What the code and evidence support

| Finding | Verification and decision |
| --- | --- |
| Too little diverse teacher data | The student fit uses 4,800 original + 4,800 noisy + 6,400 student-continuation rows = 16,000. Repeated 16,384 optimizer updates do not create new physical experience. Scale coverage and iterative student-state collection, not just optimizer steps. |
| Architecture/data confounding | Confirmed: no matched phase-free MLP/GRU/null-graph comparison exists. Earlier MLP 9/10 versus graph 8/10 used different budgets and the old reference-conditioned setup. No anatomical advantage has been demonstrated. |
| Random I/O, shallow stateless graph | Confirmed 1,024 sampled inputs, 512 reachable/disjoint outputs, two propagation rounds, no carried state. Wiring is fixed, but current encoder/decoder and neuron gains/biases learn; calling it entirely fixed random features is too strong. |
| Missing memory | A plausible hypothesis, not a diagnosis. Position, velocity and muscle state can encode gait without a teacher clock. Hidden teacher-reference information, measurement history and partial observations may still make recurrent students useful. Test them directly. |
| Noisy small gates | Confirmed. Wilson 95% intervals: 6/8=40.9–92.9%, 5/8=30.6–86.3%, 3/8=13.7–69.4%. These fixed screens are neither an estimate of deployment reliability nor a causal comparison. Old decisions remain unchanged; future comparisons use paired larger evaluations. |
| Predictor detour | Confirmed. Action-ranking and some heel medians improved, but no controller benefit was measured. Stop the series. Any future learned model needs downstream task benefit and a cost comparison with native search, not another mandatory proxy-only fitting loop. |
| Native simulation cannot run a game | Not established. 1,389 physics steps/s at 2 ms is 2.78 simulated seconds per wall second for that fixture. The full-body teacher smoke measured 89.8 control decisions/s at 20 ms. Neither includes a complete interactive renderer. Measure single-character p50/p95 latency. |
| Simulator is a perfect cheap planner | It is the authoritative model for this simulated task, but numerical limits and search cost still matter. Native sampling/CEM already produced 3/4 moderate recoveries in an older setup; distillation failed. Port/reuse that evidence, do not present search as wholly new or guaranteed cheaper. |
| Game integration missing | Confirmed: the room sensor is a calibration fixture. Steering, closed-loop room navigation and swatter behavior are not learned. See the separate one-page slice plan. |
| Repository hygiene | Confirmed no initial commit; artifacts/,.venv/,vendor/ already ignored. About 4.9 MB of untracked source/docs, not 90 GB of committable code. Keep the evidence tree out of Git and preserve hash-referenced paths. |

Sources inspected locally: `graph_policy.py`, `student_coverage_fit.py`,
`teacher_distillation.py`, student/balance physical reports, `graph-pilot.md`,
`resources.md`, the existing native-batch benchmark and local recovery search.
This review does not claim a full audit of every historical learner.

## Replacement experiment

**Primary outcome:** sustained commanded locomotion and balance after disturbances.
Teacher imitation is pretraining; eventual task-only control has no teacher clock,
reference or pose loss. Learned motor output in the main research track must still
pass through the graph. Non-graph models are diagnostic controls, not silently
deployed replacements. Do not change the physical body and learning algorithm
simultaneously and attribute an improvement to one.

1. **Measure collection scaling once.** The new current-body benchmark compares
   serial and 4-worker teacher collection on identical new training cases, with
   independent simulator/teacher state and one Torch/BLAS thread. Existing old-body
   serial/two-thread evidence is reused. Expand to 8/16 workers only after actual
   memory/throughput evidence and AIRA admission. The machine is shared; 16 hardware
   threads do not mean 16 free cores or linear speedup.
2. **Build a larger common sequence bank.** Target 1.6 million genuinely new labelled
   decisions (100× the 16k baseline), with 16k/160k/1.6M nested data-dose comparisons.
   Use diverse initial gait states, bounded command changes supported by the
   teacher, disturbances and student-visited states. Multiple DAgger rounds query
   a teacher on each current student's states, then pool labelled sequences across
   all comparison arms. Record the policy that generated every state and keep the
   same common bank for the matched fit. Include counterexamples, teacher failures
   and coverage counts; do not turn bad teacher takeovers into recovery targets.
   If the teacher cannot handle a region, use separately qualified native search
   or task RL rather than multiplying incorrect labels. Never extrapolate source
   seed IDs that only index a small existing archive into independent starts.
3. **Run a matched initial comparison.** Phase-free MLP, GRU and current graph,
   three initialization seeds each; identical physical inputs, muscle grouping,
   sequence bank, normalization, losses, sample exposure and fixed endpoints.
   Match prior training exposure as well: do not compare an inherited pretrained
   graph with fresh MLP/GRU weights and call the difference architectural.
   Report parameter counts, optimizer updates, physical decisions and wall time;
   a separate compute-matched view complements data-matched results. Train the
   GRU on contiguous sequences with explicit episode resets, burn-in, masks and
   truncated BPTT. No phase supplied to either actor. Compare learning curves at
   predeclared data doses, without selecting arbitrary intermediate checkpoints.
4. **Then isolate wiring and recurrence.** Add sign-aware directed degree-preserving
   rewiring, same-size/sparsity random wiring and encoder→decoder control, keeping
   I/O sizes and comparable interface authority. Report graph reachability and
   compiled edge counts; rewiring can otherwise change effective model size.
   Use several null-graph seeds, not one lucky shuffle. A recurrent graph branch
   carries leaky activity through time and decodes only through its graph state;
   qualify BPTT/reset semantics. Recurrent full-brain computation is not equivalent
   to the current two-hop compiler and must be measured under VRAM limits.
5. **Evaluate physical control at useful scale.** At least 100 independently sampled
   start/disturbance cases per condition, paired across models; include calm,
   short lateral jabs, sustained shoves and repeated mixed pushes. Default 30 s
   horizon exposes delayed falls. Three training seeds prevent one fit from being
   treated as architecture evidence. Report success with Wilson intervals,
   Kaplan–Meier survival, restricted mean time-to-fall, commanded progress/error,
   recovery time and foot clearance/load timing. Invalid episodes are separate
   adverse outcomes, not ordinary right-censoring. Use paired/cluster bootstrap
   by episode/start family for differences; correlated branches are not independent
   trials. Numerical repeat probes estimate repeat variability separately.
   Keep final tests closed until method selection is finished. Existing 6/8 gates
   remain historical screens, not retroactively altered results.
6. **Use native search for useful labels.** Reuse `local_plan.py` and the completed
   older-body search evidence. Port saved-state/teacher handling to the current
   quaternion body. Start bounded CEM/predictive sampling over smooth muscle-group
   corrections, horizon 0.4–1 s, then verify 30 s unassisted follow-through. Score COM
   velocity, reach/clearance, contact support, progress and effort, not teacher
   timestamp. Charge every candidate simulation to the experience/cost budget.
   Planning during data generation is labelled assistance; learner evaluation
   runs without it. A best sampled plan is not yet feedback or transferable skill.

The next measured milestone is the collection benchmark, not an assertion that
the 1.6M bank or architecture comparison is already running. Do not launch another
predictor fit while this work is pending.

## Resources and practical limits

The completed current-body check measured **104.44 decisions/s serial versus
83.72/s with four threads**, with exact actions/observations/final-state parity
and 8/8 two-second teacher completions per schedule. Scope peak was 3.74 GiB
under a 4 GiB cap. Four threads were slower. A follow-up four-process check completed the same
eight cases with exact parity at **227.31 decisions/s** (2.18× serial), peak
5.82 GiB under an 8 GiB cap. This is the initial collection backend. Projecting
that short-run rate gives about 1.96 h for 1.6M decisions, before overhead. At the measured serial loop
rate alone, 1.6M rows would take about 4.26 h, excluding setup and rejected cases.
These short teacher cases do not establish learner recovery.

At an **assumed**, not yet measured, aggregate 200–800 labelled decisions/s,
1.6M labels require 0.56–2.22 h of collection; qualification/takeover searches and
setup add time. The existing old-body 4-world benchmark measured 135.4 decisions/s
serial and 195.5/s with 2 threads; that does not establish current teacher scaling.
Storage for 2304 float32 inputs plus 700 actions is 19.2 GB for 1.6M rows before
compression/metadata. Stream sharded sequences; keep full native states at episode
starts and selected diagnostic points, rather than duplicating every large trace.

Five conditions×100 cases×30s×50 decisions/s is 750k decisions per trained model;
nine fits make 6.75M evaluation decisions before early falls. At 200–800/s this is
2.3–9.4 h, plus model loading/rendering. Training cost must be benchmarked for each
architecture and data dose; do not promise robust control tomorrow from raw GPU
availability. Initial GPU fitting target 3–7 GB aggregate, only after a qualified
CUDA/pacing path; historical CUDA failures are not waived. Night 8 GB cap and
daytime 5 ms/10 ms synchronized pacing/<10GB still apply. No paid compute.

Use one shared experiment/collection driver and one bounded segment supervisor.
Hash assets/data/source once per immutable campaign, retain per-shard provenance
and exact resume tests, but batch routine checks. New algorithm/data/reset/optimizer
semantics require focused tests; each parameter sweep does not need a new family
of copied launch/review scripts. Preserve existing sealed files instead of editing
their hashes to make old qualifications pass.

## Literature checked against primary sources

- [DAgger, Ross et al. 2011](https://proceedings.mlr.press/v15/ross11a.html): train on
  learner-induced state distributions. It does not prescribe a universal 100× or
 1,000× dataset multiplier. Our data expansion is a testable local choice.
- [DEP-RL](https://arxiv.org/abs/2206.00484) and
  [Lattice](https://arxiv.org/abs/2305.20065): exploration methods relevant to
  overactuated muscle control. They motivate later exploration comparisons;
  neither supplies evidence that our current graph or teacher bank is adequate.
- [MuscleVAE](https://arxiv.org/abs/2312.07340): muscle-space PD control and a
  model-based skill representation, with a different control formulation. It
  is not a drop-in replacement for our direct 700-muscle graph actor.
- [MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc): supplies predictive
  sampling/CEM and other planners. Useful reference for native search; published
  real-time demonstrations do not establish our 700-muscle planning latency.

Annotated fly sensory/descending interfaces remain a scientifically useful next
step once basic architecture effects can be measured; random interfaces should
not be described as a biologically mapped visual system.
