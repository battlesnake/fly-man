# Complete-endpoint intrinsic fit audit

After the declared native physical review, inspect the completed16384 endpoint
once on the same saved five datasets as the frozen-graph coverage audit:4800
original teacher rows,4800 noisy continuations,64 first corrections,4736 later
steps,3825 excluded old student-takeover rows. Reuse all saved baseline metrics;
do not repeat fresh/frozen actor evaluations or any physical rollout.

Report action/excitation error and encoder saturation with the existing metric
implementation, plus the number/magnitude of changed neuron gains/biases versus
fresh initialization. Verify all input and endpoint hashes, complete result,
normal continuation runtime and unchanged weights. No optimizer, new teacher
query, simulation, alternative actor or intermediate selection. Fitting error
and parameter changes do not establish stable walking or explain a fall.

Script scripts.audit_intrinsic_fit, output
artifacts/verification/intrinsic-fit-error-20261105. CPU1.5GiB,one thread,
runtime/outer/AIRA180/210/240s, or combined sequential gallery scope with the
same memory cap and240/270/300s. No GPU. Save the measured costs and interpretation
alongside all native outcomes. Preserve both retained pins/final tests.
