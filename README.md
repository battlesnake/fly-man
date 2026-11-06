# Human Fly

A simulated human controlled through a trainable fruit-fly connectome. The intended
game character searches a room for an exit, mistakes glass for open space, flees a
fly-swatter, and eventually responds to hits with gestures.

**Current result:** simulation, teacher control, graph muscle control and replay
viewers work. Robust disturbance recovery and phase-free movement do not yet work.
An older phase-free fit passed 6/8 short calm and 3/8 mild-push trials and was
rejected. The current matched fresh graph/MLP/GRU comparisons also remain weak:
no 30-second survivors in the completed reviews. No connectome advantage is established.

**Current work:** larger, diverse teacher/student-state datasets and matched
MLP/GRU/graph comparisons, with larger paired physical evaluations. The learned-
dynamics predictor series is stopped; it produced no new controller improvement.

- [Current status and what's actually running](docs/status.md)
- [Design review, corrections and revised experiments](docs/design-review-20261106.md)
- [One-room game slice](docs/game-slice.md)
- [View recorded runs](docs/run-viewer.md)
- [Training plan](docs/training-plan.md) and [measured resource costs](docs/resources.md)
- [Current operational handoff](ops/next-review-request.md)
- [Detailed historical evidence](docs/progress.md) and [archived overview](docs/archive/README-20261106.md)

The main research controller sends all learned muscle commands through the fly
graph. A conventional or kinematic stand-in in a separate game prototype must be
labelled. Teacher-assisted collection, offline search, replays and successful
prediction models are not autonomous graph-control results.

Assets/checkpoints/recordings live under ignored `artifacts/` or task directories
under `/home/mark/tmp`; they are not Git source. Existing source pins and setup are
in [Stage 0 reproduction](docs/stage0-reproduction.md). Follow [AGENTS.md](AGENTS.md)
for AIRA, scratch and GPU limits, and inspect the current handoff before launching
anything. Keep checkpoints, failed results and unopened final tests intact.
