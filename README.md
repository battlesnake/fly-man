# Human Fly

A simulated human controlled through a trainable fruit-fly connectome. The intended
game character searches a room for an exit, mistakes glass for open space, flees a
fly-swatter, and eventually responds to hits with gestures.

**Current result (9 November, Claude):** a phase-free MLP student trained for
262k updates walks unassisted for 30 s in **96/100** calm development cases
(privileged teacher: 82/100) and survives 36/100 lateral jabs (teacher 17/100).
The earlier zero-survivor results were undertrained. Wind and back shoves still
defeat every controller. See [Claude results](docs/claude-results-20261109.md).
The fly-graph student has not yet been trained with the same recipe.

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
