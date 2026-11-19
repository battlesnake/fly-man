# PufferLib (5.0 branch) against our tracker trainer — what is worth borrowing

Read on 19 Nov 2026 (CPU only; source cloned to `~/tmp/human-fly/claude/pufferlib-ref/src`, commit ea7f989).
Scope: `src/pufferl.cu`, `src/algo.cu`, `config/default.ini`, the Protein sweep and the docs page. Compared with
`scripts/gpu_tracker.py`. Nothing in the trainer was changed (the 20 Nov night loads it at 01:00).

## Verdict

Not a dependency: the environments are C/CUDA rewrites and the trainer is one fused CUDA program, so our
simulator, graph policy, anchor and tripwire would all have to be rebuilt inside it. Three ideas transfer.

## What the measurements say about trainer speed

Arm B of 16 Nov (192 iterations, median): `collect_s` 19.4 s, `update_s` 1.67 s, 845 decisions/s. The simulator
rollout is 92% of an iteration. PufferLib's headline gains (CUDA graphs on the update, async learner/actor
pipelining, fused kernels) can only act on the other 8%; async pipelining would save at most about 8% and the
compute lock rules out overlap anyway. **Do not spend effort on update speed.**

## Side by side

| Item | PufferLib | Ours | Take |
|---|---|---|---|
| Surrogate | PPO ratio clip 0.2, value clip 0.2, vf_coef 2 | PPO ratio clip 0.2, separate critic, grad clip 1 | same |
| Advantages | GAE (λ 0.90, γ 0.995), batch mean/var normalisation | GAE (λ 0.95), batch normalisation | same |
| Steps per rollout | many minibatches, replay ratio 1 | one full-batch actor step per epoch, KL-checked, adaptive `lr_mult` | ours is deliberate (the KL region is the limit) |
| Trust region | ratio clip only | ratio clip + KL check + revert + anchor + tripwire | ours is stricter, keep |
| Optimiser | Muon (orthogonalised Nesterov momentum, global grad clip), lr 0.015 | Adam, base lr 1e-6, reference layer ×100 | idea 2 below |
| Schedules | cosine anneal of lr and `ent_coef` to a floor | none (σ fixed in practice) | idea 1 below |
| Exploration noise | state-independent `logstd` per action, clamped to [-20, 2], `ent_coef` 0.001 | state-independent `log_std` (138), no entropy term | see σ finding |
| Reward | clipped to [-1, 1] in the trainer | imitation reward within [0, 1] | nothing to do |
| Hyperparameter search | Protein: Gaussian process + genetic search, cost-aware, Pareto pruning | hand-picked σ ladder, one night per arm | idea 3 below |

## Finding: our σ is a fixed hyperparameter, not a learned one

`std` in `metrics.jsonl` stays at 0.1353 (to four digits) over all 193 iterations of B and 137 of C. `log_std` is in
the Adam group at lr 1e-6 with 4 actor steps per iteration, so it can move by at most about 1e-3 in log σ over the
whole run. So tonight's D/E/F ladder (σ 0.135/0.25/0.35) compares fixed noise levels, and a run cannot lower its
own noise as it learns. (That also means the wide-σ arms keep that noise at evaluation-time training distribution
only; evaluation is noise-free.)

## Ideas worth borrowing, ranked

1. **Scheduled σ (borrowed from the lr / entropy cosine anneal).** High σ early, where the first updates need
   room inside the KL region, then anneal to a smaller σ so the late policy is closer to the deterministic
   one that is evaluated. Cheap: a `--std-end` and a cosine or linear schedule on `log_std` per iteration. Decide
   after tonight: if E/F beat D at matched iteration, anneal from the winner's σ; if not, skip. Test on the CPU
   dry run first (a one-line schedule, no new state).
2. **Muon for the reference encoder (2D weight only), one offline test.** Muon makes each step's size depend on
   the learning rate and not on the gradient's scale, which suits a zero-initialised layer whose gradients are
   tiny. Risk: it could blow the KL on the first step; the revert and `lr_mult` already catch that. Worth one
   CPU smoke comparison (500 steps on a fixed rollout, measured as KL per step and loss decrease) before any GPU
   night; no more.
3. **A cost-aware sweep (Protein), only once there is a cheap proxy.** At about 3 h per 100 iterations a night
   buys three points, too few for a GP. A sweep becomes useful only if a short run (for example 20 iterations)
   predicts the dense-grid gain at 100 iterations. First task: test that on the saved B and D saves (score at
   iteration 25/50/100 against final). If it predicts, sweep σ, reference lr scale, KL target and walk share on
   CPU-evaluated proxies; if not, stay with hand-picked ladders.

Not borrowed: CUDA graphs and async pipelining (8% of an iteration), the MinGRU policy (our policy is the graph
network), value clipping and shared-trunk critic (we use a separate critic), reward clipping.

## What I will do next

- After tonight's wrap-up, test idea 3's proxy question using the equal-iteration saves already on disk.
- Idea 1 depends on tonight's result; implement it in a branch or after the arms finish, never while a night unit
  is waiting to launch.
- Idea 2: one CPU smoke, low priority.
