# Recovery-state curriculum preparation

The user wants feedback that finishes recovery across many steps. The completed
PPO and teaching endpoints remain rejected. The longer endurance audit is
separate and cannot be used to fit development cases 111/114.

Next bounded hypothesis: nominal resets give little practice from an already
disturbed but recoverable body state. Prepare initialization prefixes from the
three independently verified searched training trajectories (761/762 only), at
2.0, 2.8, 3.6 and 5.0 seconds. Each state lies on an actually successful native
trajectory; this establishes at least one subsequent successful action sequence,
not a guarantee that a feedback controller can recover its neighborhood.

Create these states by replaying the frozen graph and the recorded bounded plan
from native reset. Do not approximate MuJoCo caches from qpos alone. The plans
are used only to initialize training worlds, never by the learned actor during
its evaluated behavior. Source future actions/forces are not observations.
Verify every replayed prefix against saved qpos/qvel/activation, full integration
state, normalized actor observations and applied commands; repeat all twelve
prefixes exactly, including critic observations. Keep actual impact-trace and
previous-muscle-control state. No development/final-test records enter this bank.

Only after this bank passes may a separately qualified opt-in collector mix
50% nominal resets and 50% these recovery prefixes. Initialization transitions
must be counted as compute, excluded from PPO returns/advantages, and separately
identified in episode records. Unchanged nominal resets still use the existing
random-disturbance distribution. Recovery-prefix worlds retain their actual past
force history and no additional scheduled forces. Old actor weights remain
frozen; any learning starts from the original zero continuous readout c666…,
never the failed teaching/PPO weights. This changes the reset distribution, not
the reward, action architecture or exploration law.

This document covers preparation/qualification. A later, conditional fixed
endpoint is now declared in `ops/recovery-prefix-learning-20261103.md`; actual
collector/PPO qualification must pass before it can start. No new learned
recovery is claimed. Prefix preparation is CPU-only, two threads, AIRA 3 GiB
host cap, 600 s runtime and 660 s outer timeout. Preserve all failures.

Implementation preparation: `human_fly.prefix_recovery.PrefixRecovery` now exists
as an isolated optional collector. The trainer now exposes an engineering-only
`--recovery-prefix-bank` route, hard-limited to 768 optimized decisions. It is
not qualified yet; the separately declared larger endpoint remains guarded
by the actual qualification report.
It verifies each replay against the bank, retains actual cue/previous control,
and separates initialization transitions, past impulses and return from learner
rollouts. Its constructor preserves the trainer's global torch RNG while loading
the fixed initializer. Syntax checks alone do not establish these properties in
operation; actual collector/reset/optimizer tests remain required.
