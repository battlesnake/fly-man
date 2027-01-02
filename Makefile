PYTHON := .venv/bin/python
PYTHON_CUDA ?= /usr/bin/python3
CONFINED := ./scripts/run_confined.sh
TEST_TARGET ?= discover -s tests -p "test_*.py"
SCRIPT ?= scripts/check_fullbody_viewer.mjs
CMD ?=
ARGS ?=

.PHONY: help py-compile test-core test eval-cpu vision-gpu train-gpu viewer playwright confine-stats confine-budget

help:
	@echo "Human Fly confined task runner (uses scripts/run_confined.sh + aira confine):"
	@echo "  make py-compile              compile active Stage 10 scripts (1G/2G, 2 CPUs, 5m)"
	@echo "  make test-core               run core Stage 10 unit tests (2G/4G, 4 CPUs, 20m)"
	@echo "  make test [TEST_TARGET=...]  run unittest target (2G/4G, 4 CPUs, 20m)"
	@echo "  make eval-cpu CMD='...'      run CPU eval under eval-cpu quota (4G/6G, 4 CPUs, 35m)"
	@echo "  make vision-gpu ARGS='...'   run Gentle GPU vision training (4G/6G, 4G VRAM, 4 CPUs, 60m)"
	@echo "  make train-gpu SCRIPT=... ARGS='...'  run Gentle GPU training (6G/10G, 4500M VRAM, 4 CPUs, 60m)"
	@echo "  make viewer ARGS='...'       build web viewer bundle (6G/9G, 4 CPUs, 45m)"
	@echo "  make playwright [SCRIPT=...] [ARGS=...]  verify viewer in Playwright (2G/4G, 4 CPUs, 10m)"
	@echo "  make confine-stats           show repo aira confine peak RSS/OOM history"
	@echo "  make confine-budget          show recommended memory budgets"

py-compile:
	$(CONFINED) compile -- $(PYTHON) -m py_compile \
		human_fly/axis_symmetry.py \
		human_fly/arena_rollout.py \
		human_fly/muscle_mapper.py \
		human_fly/terrain_arena.py \
		human_fly/flywire_dac_policy.py \
		human_fly/flywire_dac_vision.py \
		scripts/train_axis_loco_teacher.py \
		scripts/train_hier_omni_teacher.py \
		scripts/train_flywire_dac_s5.py \
		scripts/train_flywire_vision_s5p2.py \
		scripts/build_flywire_s5_dac_viewer.py

test-core:
	$(CONFINED) test -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 $(PYTHON) -m unittest \
		tests.test_axis_symmetry \
		tests.test_muscle_mapper \
		tests.test_terrain_arena \
		tests.test_flywire_command_dac \
		tests.test_flywire_dac_policy \
		tests.test_flywire_distill_s4 \
		tests.test_roll_fall_tracker

test:
	$(CONFINED) test -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 $(PYTHON) -m unittest $(TEST_TARGET)

eval-cpu:
	@test -n "$(CMD)" || { echo "Error: CMD='...' is required for eval-cpu" >&2; exit 2; }
	$(CONFINED) eval-cpu -- bash -c '$(CMD)'

vision-gpu:
	$(CONFINED) vision-gpu -- $(PYTHON_CUDA) -m scripts.train_flywire_vision_s5p2 $(ARGS)

train-gpu:
	@test -n "$(SCRIPT)" || { echo "Error: SCRIPT=... is required for train-gpu" >&2; exit 2; }
	$(CONFINED) train-gpu -- $(PYTHON_CUDA) $(SCRIPT) $(ARGS)

viewer:
	$(CONFINED) viewer -- $(PYTHON) -m scripts.build_flywire_s5_dac_viewer $(ARGS)

playwright:
	$(CONFINED) playwright -- node $(SCRIPT) $(ARGS)

confine-stats:
	aira confine --stats --by command --limit 25

confine-budget:
	aira confine --budget --limit 25
