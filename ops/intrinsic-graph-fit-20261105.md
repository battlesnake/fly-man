# Learning intrinsic graph responses — 5 November 2026

The completed physical-error coverage fit passes 4/8 short calm walks, below
the unchanged 6/8 admission gate. Its old excluded correction-state error remains
large. This does not diagnose the falls. Recent fits train the sensory encoder
and motor decoder while freezing existing per-neuron gains and biases. Test
whether adapting those nonlinear graph responses helps the same physical task.

Change only the trainable parameter set: encoder, decoder, raw_gain and bias.
Signed connectome weights, connectivity, interfaces, two message rounds, input
normalization, body, data, sampler, optimizer, dose and review gates remain fixed.
Positive gains use the existing softplus(raw_gain)+0.1 formula. Biases are neuron
excitability parameters, not new edges or a state-to-muscle bypass. The actor
remains a physical-state/command graph with no teacher clock/phase/reference.
This is an artificial trainable connectome controller, not biological learning.

Fresh initializer 7d09 only; never rejected 261b or engineering weights. Exactly
16,384 supervised updates: first 2,048 original teacher rows, then 64 original /
64 qualified noisy-state continuation rows per batch. Adam 3e-5, clip1, same
action plus excitation loss and equal leg/upper weighting. No new data or teacher
queries, no intermediate selection. Later task-only learning drops reference
and teacher losses. No new repertoire or recovery claim is implied.

Version: free-body-intrinsic-coverage-cpu-v1.
Production: artifacts/repertoire/intrinsic-graph-fit-20261105.
Qualification: artifacts/verification/intrinsic-graph-fit-20261105.
Use .venv/bin/python, pinned CPU Torch, one Torch/BLAS thread. No CUDA.

Before production, reuse sealed CPU/data/native qualifications and run 48 actual
discarded engineering updates: original and mixed 8→16 exact optimizer/RNG/counter
restore, both intrinsic tensors actually change, interface/matrix buffers remain
fixed, gains stay positive/finite, compiled checkpoint inference is exact and
full/compiled learned-parameter outputs agree within existing float tolerances.
Silenced graph must remove observation-dependent action changes. Wrong trainable
rule/method/device must refuse restoration. Then run actual zero-update CLI
launch/deadline-resume/incomplete-review refusal. Engineering weights excluded.

Qualification CPU3GiB, runtime/outer/AIRA180/210/240s; launch check CPU2GiB,
outer/AIRA240/270s, child runtime90s. Production CPU2GiB with learner/runtime/
outer/AIRA1500/1560/1590/1620s and --overnight. Estimate 35–55 learner minutes
from the previous 31.6 minutes plus extra gradients; measure actual cost. A normal
deadline may continue only this endpoint with verified optimizer/RNG/source/hash
restoration. Failed actors cannot resume. Bind each segment's completion watcher
to the actual host runtime PID/start ticks. Check running AND queued scopes.

At complete endpoint use scripts.review_intrinsic_graph_fit --training <segment>
under bounded3GiB CPU supervision. Same eight calm starts40–47 for6s, >=6/8 and
zero invalids; only then eight mild pulses6s, >=6/8 and zero invalids; only then
eight calm30s, >=6/8 and zero invalids. All required. Preserve full falls and
compare all cases with saved frozen-graph coverage results, without new baseline
physics. Report per-case gains/regressions, not just aggregate counts. Build and
software-browser check the comparison; inspect real successful and failed clips.
Retained pins and unopened final tests remain unchanged.

If this fails, do not repeat another dose/noise sweep. Use the resulting evidence
to decide between missing physical/history information, further valid-state
coverage, or task-only control learning with a separately declared initialization.
Stop new experiments08:15, jobs08:25, report08:30 Tallinn. AIRA for heavy work;
scratch under /home/mark/tmp/human-fly. No sub-agents.
