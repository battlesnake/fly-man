## Completed 4 November, 22:08 Tallinn

The assigned review and ranked experiment plan are complete; see
[research report](../docs/rl-methods-research-20261104.md) and
[experiment shortlist](rl-research-experiments-20261104.md).
No training, GPU allocation or production-source changes were made by the agent.
Parent reviewed the deliverables and recorded their limits in progress.md.

## 4 November21:53 — user-requested RL research agent dispatched

At2026-11-04T21:54:10.941173+02:00, the user explicitly requested an agent/workflow to research current
RL and related methods useful for Human Fly, and reaffirmed duty-cycled GPU
permission. This authorizes the single research agent /root/rl_methods_research;
no additional agents are authorized/spawned by this dispatch. Do not duplicate
that research workflow. Existing instructions to preserve active experiments,
resource bounds and final-test separation still apply.

Research deliverables (in progress, not yet completed):
- docs/rl-methods-research-20261104.md: primary-source review grounded in the
  measured failures, with current methods, implementation/data requirements,
  licenses, limitations and local resource estimates.
- ops/rl-research-experiments-20261104.md: ranked bounded experiments and physical
  success/failure gates, including approaches we should stop repeating.

Scope includes muscle-control sample efficiency, model-based/world-model and
optimization teachers, off-policy/replay methods, phase-free skill priors,
physical reset/contact feasibility, recurrent/asymmetric learning and robust
feedback. Recommendations must keep learned motor commands through the fly
graph and distinguish published results from local evidence or estimates.
The research agent owns only those two new documents. Parent retains ownership
of progress/handoffs and production decisions. Agent must coordinate any GPU
benchmark with parent; current CPU training holds the compute lock. Daytime
GPU still requires synchronized5ms work/10ms pauses and<10GB aggregate project
VRAM. No GPU workload was launched by this research dispatch.

At21:52 the broad-mocap production had39,424/262,144 optimized decisions, warmup
complete; sole owned running scope, no owned queued jobs. Its method and source
remain unchanged. Existing completion watcher deadline22:09:17 remains active.
Continue fixed-endpoint/deadline handling as declared; no intermediate selection
or failed actor reuse. Research does not replace that active experiment.

