# Ranked experiments from the 4 November RL research review

These are proposed experiments, not launches or completed qualifications. Read [the full review](../docs/rl-methods-research-20261104.md), latest progress, active scopes **and queued requests** before work. Finish/review the already declared broad-mocap endpoint without changing it. Preserve both retained pins and closed final tests. No failed/intermediate/engineering actor becomes an initializer.

The primary target is stable commanded motion under unpredictable disturbances. Our new actor lacks teacher phase, but current mocap rewards still compare against a clocked reference. None of the recommendations below imply that a particular late fall has been causally explained.

All budgets below are **planning estimates**, except the cited local throughput. Use bounded AIRA jobs and task scratch under `/home/mark/tmp`. GPU proposals require the supervisor lock, aggregate monitoring and verified yielding: daytime 5 ms work/10 ms synchronized pause, <10 GB aggregate project VRAM; overnight 8 GB with 08:15/08:25 wind-down. Aim below 7 GB overnight. Do not launch these as parallel competing workloads.

## 1. Replace invalid mocap starts with physically reached short continuations

**Question:** can native sequence optimization/closed-loop teaching produce useful motion from a few quaternion-root starts, instead of asking PPO to compensate for an impossible reference reset?

**Why first:** current inverse-force mismatch is large and fitted activations worsen 20/21 holds. This tests a new dynamic correction, not another static inverse fit. InterMimic's physical-state buffer is the research precedent; our earlier recovery-prefix state handling is reusable implementation.

**Integration:** a new, versioned reset provider around `human_fly/free_mocap.py:MotionEnv.reset`, reusing exact `mjSTATE_INTEGRATION` capture/restore. Use the existing bounded native search machinery for offline teaching. Do not modify the active environment. Pose writes are allowed at reset only. Internal excitation commands, contacts and activation dynamics must generate all subsequent motion; no root assistance. Offline teacher/search outputs are explicitly labelled teaching data, never a claimed graph controller.

**Fixed first scope:** eight fresh training-only starts from two short fragments: ordinary walk and a stance/jab transition. Declare phases before new physics. At most 200,000 total search/continuation decisions, 128 candidate sequences per start, two predeclared receding-horizon replans. Preserve unsuccessful candidates and the complete count ledger. Search movement and timing jointly over 0.6 s, then validate a separate 1.5 s continuation with no pose correction. Full-state recording must include activation, contact timing and actual excitation. The other requested categories remain planned; this is a feasibility screen, not a two-skill replacement for the repertoire.

**Go/no-go:** all selected plans must replay finitely without assistance. At least 6/8 starts must complete the 0.6 s fragment with marker RMS ≤0.20 m and no fall through 1.5 s; report every start, contact/clearance and commanded-progress error. Declare the allowed monotone reference-time alignment before search so the marker metric permits bounded retiming without allowing a motion to stall. Report elapsed time and actual contact timing separately. A passing 0.6 s fragment is not a learned skill or sustained recovery. Fewer successes means improve the motion/contact preparation before fitting a student. Admit only physically successful full states to a reset bank; preserve ordinary starts rather than sampling only easy states. No current 12/14 production admission criterion is relaxed by this diagnostic.

**Cost estimate:** 1–2 engineering days, then about 0.6–1.4 h for 200k native decisions at 40–100/s, plus search overhead and review; bound the first batch to 3 h. CPU 2–4 GiB, zero VRAM is sufficient. Optional small GPU search acceleration needs a separate measurement. Existing code/data and [MJPC, Apache-2.0](https://github.com/google-deepmind/mujoco_mpc) suffice; no new gated assets. [InterMimic, MIT](https://github.com/Sirui-Xu/InterMimic) supplies a methodological reference.

## 2. Verify the new graph interface can express those corrections; then distill closed-loop

**Question:** does the new physical-state interface preserve the signals and action directions needed for the qualified motions, and can the graph reproduce them from its own visited states?

**Reuse first:** the old 205-branch authority audit, foot-history fit, dedicated mechanical-pass transmission tests and mechanical actor qualification are complete. Do not repeat them. They show useful foot authority, a negative toe-velocity history result and old-encoder saturation; they do not qualify the quaternion/2,304-input actor.

**Integration:** `human_fly/graph_policy.py:graph_features`, `latent_actions`, `expand_actions`; `free_mocap.physical_state` and normalization. Reuse existing graph-silencing/full-versus-compiled checks. On the new bank, inspect encoder saturation, normalized feature ranges, action/excitation sensitivity and grouping restrictions. A fixed 512-row saved-state audit needs no new simulation. Use only a sealed fresh initializer with its hash verified, not the rejected mocap actor or an active intermediate. Do not deploy diagnostic ridge matrices.

If a signal is lost, declare exactly one change before learning: either the already qualified concept of a separate mechanical pass through the **same graph**, or a more expressive graph-output muscle expansion. Do not simultaneously change history, grouping and reward. The learned motor output must depend on graph readout; no PD or direct state-to-muscle residual bypass. An MLP may be an offline diagnostic upper bound, never silently the deployed actor.

**Learning pilot:** after item 1 has qualified examples, perform two data-aggregation rounds, at most 20,000 new native decisions and exactly 4,096 total supervised updates. Query the physical teacher on learner-reached states; only physically validated continuations provide correction targets. Fit complete feedback behavior, including calm motion and recovery completion, rather than a sequence indexed by elapsed time. Save actual muscle commands and versioned states; mocap has no such action labels.

**Gate:** before learning, freeze six matched calm development starts and measure/publish the sealed initializer's actual survival count. Do not assume the new quaternion initializer inherits an older controller's survivors. The fixed endpoint must preserve that measured count, reproduce at least 3/4 predeclared qualified teaching cases from its own closed-loop states without assistance, and show no new invalid physics. Use four excluded training starts for correction generalization. Screen passes allow the existing wider/native/endurance review; they do not promote a controller. A lower action MSE alone fails the hypothesis.

**Cost estimate:** 1–2 engineering days for audit and one interface choice; 1–3 h bounded CPU collection/fit/review, 2–4 GiB host. A small fit may use paced CUDA with an estimated 1–3 GB aggregate project footprint, but CPU is adequate. [DAgger paper](https://proceedings.mlr.press/v15/ross11a.html); native implementation can reuse our own collection/fitting code and existing asset licenses.

## 3. Compare replay-based task-only recovery with matched PPO

**Question:** does reusing successful and failed native experience improve physical learning per decision/hour once teacher-clock and action-anchor losses are removed?

**Prerequisite:** a useful approved initialization and physically valid reset bank. Keep the current fixed experiment unchanged. The comparison is a new declared method, not continuation of a rejected endpoint.

**Integration:** a separate learner using the existing native environment/recorder, graph actor, ordinary twin Q critics and host replay. Use one small SAC implementation or faithful [CrossQ, MIT](https://github.com/adityab/CrossQ); do not combine several off-policy methods. Reparameterized sampled commands must pass through the graph's mean/readout, with exact action transform/log-density tests. Keep explicit terminal versus time-limit handling, invalid-transition refusal, replay/RNG/optimizer checkpoints and fresh physical episodes on resume.

**Fixed first scope:** one SAC/CrossQ endpoint and one matched PPO endpoint, each 1,048,576 native decisions from the same qualified initialization and training distribution. Up to 50k compact transitions in host replay, batch 128, update-to-data ratio 1 initially. Task-only commanded velocity/heading, bounded posture/load costs, fall termination, moderate short/long impulses and calm trials; **no reference phase/pose reward, walking anchor or style loss**. Use the same observation, graph, disturbance distribution and objective in both arms. Engineering qualification precedes both; this is not an algorithm comparison if these differ.

**Gate:** paired 30 s development review against initialization and matched PPO. Require no loss of calm survivors, no new invalid physics, at least two additional sustained recoveries among ten predeclared moderate lateral cases, and no reduction in commanded progress or previously qualified back-shove recoveries. Save per-pulse recovery/censoring, foot contacts and full falls. Native physical performance per simulated decision and elapsed hour are the main metrics. A single-seed gain only admits a three-seed confirmation, not a robust-controller claim. If all arms fail, inspect reset feasibility/representation/critic calibration before another noise sweep.

**Cost estimate:** 3–5 engineering days for qualified replay/actor integration. Two endpoints cost roughly 6–15 h at current native rates before additional off-policy update overhead; reserve 1–2 days of bounded execution. Expect 3–5 GiB host including replay; small CUDA critics/graph batches target 2–4 GB aggregate project VRAM, unmeasured. A few million decisions remain a pilot for this body. No external dataset is required; use only model-compatible genuine transitions. AWAC is a later option if item 2 supplies enough qualified actions, not a second simultaneous algorithm.

## 4. Train a compact shadow dynamics model before any imagined control

**Question:** can a small learned model predict/rank corrective action effects well enough to reduce expensive native search or train the graph with short model gradients?

**Why promising:** [SuperMimic](https://supermimic.github.io/) demonstrates analytic policy gradients through learned local dynamics. Its published robot system and the independent muscle port are not direct reproductions here. The port's 23 GB Torch default is disallowed; its phase/future-target policy and 694-muscle locked-hands body differ from ours.

**Integration:** new analysis-only module alongside the native collector, using complete quaternion-root transitions. Three independent 3×256 or 3×512 MLPs, state increments plus contact/failure heads; analytic activation update only after parity. Keep native muscle geometry, equalities and orientation conventions. Do not copy the port's gated AMASS data or overwrite our model. The world model is a teacher/predictor; any later learned motor policy still runs through `ConnectomePolicy`.

**Fixed first scope:** at most 100k existing compatible training transitions, supplemented only if key disturbance/contact regions are absent; 20,000 model updates, sequence length 8, batch 64. Split whole episodes/start conditions; reserve 20% before fitting. No policy update. Compare with constant-velocity/analytic-activation baselines over 1, 5 and 10 steps. A held-out native proposal test uses 32 fresh training states × four fixed bounded candidate sequences; at most 10k new native decisions including follow-through.

**Gate:** at 0.20 s, improve prediction error over the simple baseline by ≥20% in each of calm and disturbed strata; foot-position median error ≤2 cm, root-velocity median error ≤0.2 m/s, contact-event F1 ≥0.9, observed touchdown error ≤40 ms. Report tails and censoring, not just medians. Proposal ranking correlation ≥0.6 and ≥70% of predicted improving proposals actually improve the declared physical objective in native continuation. Any systematic invented support or undetected invalidity fails. These engineering thresholds are prospective and should be fixed in the declaration, never tuned after viewing results.

Only a pass permits a separate short-horizon model-gradient or teacher-search endpoint. Begin at 5–10 imagined decisions, uncertainty-constrained, with native replay refresh and frozen model weights during each policy update. Longer survival in imagination cannot qualify recovery.

**Cost estimate:** 2–4 engineering days; model fit 0.5–3 h paced GPU, 1–2 h CPU data/validation, subject to measured throughput. Target 2 GB allocator and estimated ≤4 GB aggregate project VRAM initially; host 3–5 GiB. Published port budgets do not predict this smaller model's speed or accuracy. [Pinned Apache-2.0 port](https://github.com/kaibohex/muscle-supermimic/tree/d73bbcb866da83bef186a730547ab09ecb96bd3d), [TD-MPC2, MIT](https://github.com/nicklashansen/tdmpc2) are code references. The shadow experiment can proceed after useful data exists without waiting for item 3, but jobs remain coordinated and bounded.

## 5. A small phase-free movement prior, then remove it for recovery

**Question:** can a distributional motion prior teach a transferable repertoire without forcing a reference timestamp?

**Integration:** an AMP-style transition discriminator and expert sampler alongside a working task learner; no reference frame in actor input. Use only comparable kinematic features available in both physical and reference data. If contacts are inferred from kinematics, apply the same inference to both domains; do not let the discriminator trivially distinguish real forces from missing mocap forces. Supply skill/rate/latent command through graph inputs. Keep all physical actuators through the graph.

**Fixed first scope:** two admitted families, locomotion and stance/strike, followed by sport/dance only after this pilot. One 1,048,576-decision endpoint with a small discriminator and moderate style weight; a predeclared task-only comparison with the same data/init. Use 0.9–1.1× rates and physically qualified reset states. Do not assume the 303 source BVHs are 303 physically executable skills. Later task-only recovery sets discriminator/reference/anchor loss weights exactly to zero at a declared boundary.

**Gate:** ≥80% completion on 20 fixed development commands across both families, no numerical invalidity, no reduction in matched 30 s calm survival, and 8/10 physically successful transitions between family commands without a pose reset. Apply separate random-time impulses and report contact timing/clearance, commanded motion and recovery. Skill completion alone cannot qualify strong-push recovery. If the prior reduces recovery, lower style pressure only in a new declaration, or use the task-only branch.

**Cost estimate:** 2–4 engineering days; 3–8 h per 1M endpoint at current native rates plus discriminator work, 2–4 GB estimated project VRAM for small batches. Full repertoire likely needs multi-million-step runs; no credible exact completion estimate yet. Use [MimicKit's Apache-2.0 AMP/ASE implementation](https://github.com/xbpeng/MimicKit) as reference; retain ACCAD CC BY 3.0 and CMU attribution/no-resale terms. Original ASE/CALM implementations are research/evaluation-only. SMP's larger diffusion prior is a later option; it is unnecessary for this first two-family test.

## Sequence and what not to repeat

Do item 1, reuse/extend item 2 only where the new interface differs, then choose item 3. Item 4's shadow model can use the resulting data before a full policy comparison finishes. Item 5 follows a usable physical low-level policy. Do not implement five competing learners at once.

Do not repeat the failed static activation fits, old recovery-prefix/reset qualifications, eight-coordinate response audit, fixed history regression, lambda=1 endpoint or rejected actor reviews. Reuse their evidence. Do not launch a full Dreamer, TD-MPC2 default, AMP cluster configuration or muscle-supermimic default merely because code is available. Do not change simulator contacts/rig and algorithm simultaneously and call it an algorithm improvement. Keep a method's data, model, objective and resource accounting explicit so a success tells us what actually helped.
