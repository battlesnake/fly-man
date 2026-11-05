# Separate measured-feedback pass through the same frozen graph

Declared after the additive foot-channel test completed. Its fixed projection
only modestly improved vertical toe-velocity decoding (.412→.390 and .436→.405
m/s), with right-foot R² still negative. It does not justify claiming that the
new foot information is reliably available to a controller.

Test a distinct sensory architecture: a separate pass through the same signed
graph, driven only by explicit current mechanical measurements. The old gait
pass and weights remain unchanged. This is a second computation through shared
graph wiring/parameters, not biological recurrent dynamics or an independent
body-to-motor bypass. There is no motor head, controller evaluation or learning
in this transmission diagnostic.

Use exactly the prior964 fit761 /699 check762 saved frames. The43 supplied
features are the eight scaled foot quantities from the additive test followed
by the existing35 aligned critic features (COM, angular momentum, body attitude,
feet/support and regional momentum). Clip all supplied components to±5. Map
them to the1024 input logits with a fixed normal projection of standard deviation
.25/sqrt(43), seed27110401, replacing the old body-encoder logits for this
diagnostic pass. Propagate through both graph rounds and layer normalization.
No lag/amplitude/seed sweep. A temporary hook is diagnostic-only and is removed
before any baseline command check.

Fit one fixed1e-3 ridge decoder for the same eight foot targets. This deliberately
tests transmission of supplied quantities, not prediction from independent
inputs. Reuse saved baseline predictions. Verify target/time/source hashes,
all graph weights, zero silenced output and exact restored baseline commands.
With fixed supplied mechanics, changing the old normalized observation must
leave this separate pass exactly unchanged. Report current-encoder logit scales,
tanh saturation and additive-channel scale from these saved inputs, to quantify
whether input dominance is plausible without declaring it the sole cause.

Save all per-recording and pooled errors/predictions and projection provenance;
never save diagnostic regression weights as an actor. Good transmission would
support a separately declared native-only zero correction actor with its gait
pass preserved, followed by real optimizer/reset qualification and fixed physical
gates. Do not start learning merely because a supplied variable can be decoded.

CPU2GiB, two Torch/BLAS threads, bounded540/600s, AIRA and overnight cutoff. No
new dynamics, final/development seeds, GPU or learner experience.
