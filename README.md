# Human Fly

A simulated human controlled through a trainable fruit-fly connectome. The intended
game character searches a room for an exit, mistakes glass for open space, flees a
fly-swatter, and eventually responds to hits with gestures.

**Current result:** all 27 matched graph/MLP/GRU fits and 13,500 physical trials
are complete, with zero 30-second survivors and zero numerical invalids. Increasing
expert data from 16k to 1.6M rows did not solve phase-free walking. The privileged
teacher survives 82/100 calm trials but fails many disturbances. No connectome
advantage or new robust recovery controller is established.

**Next work:** inspect the saved teacher replays, then qualify useful labels on
current student-visited states and continue the matched controls. The larger bank
contains expert-state coverage, not current-student DAgger. The learned-dynamics
predictor series is stopped. No training or collection is currently running.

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
