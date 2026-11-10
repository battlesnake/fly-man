# Human Fly

A simulated human controlled through a trainable fruit-fly connectome. The intended
game character searches a room for an exit, mistakes glass for open space, flees a
fly-swatter, and eventually responds to hits with gestures.

**Current result (10 November, Claude):** the **fly-graph student** (every muscle
command through the FlyWire graph) walks unassisted and recovers from many
disturbances. On the 400 development cases not used for model selection it
survives 30 s in 80/80 calm, 54/80 wind, 47/80 lateral-jab and 32/80 back-shove
cases (before balance training: 70, 0, 23, 1). It was taught by a teacher given a
human balance rule (foot placement from the extrapolated centre of mass) via
DAgger with motor noise, and now matches that privileged teacher. Mixed
multi-pulse pushes still defeat every controller. See
[Claude results](docs/claude-results-20261109.md), sections 7-9.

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
