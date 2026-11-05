# Inspect the newly qualified back-shove candidate

The supervised 4,096-update force-cued fit improved back-shove recovery on the
existing development comparison. Inspect three explicitly selected starts:
113 (new survivor), 119 (new recovery label despite prior survival), and 110
(both parent and candidate already recover). These are descriptive selected
examples, not additional independent success-rate evidence or fitting data.

Use saved candidate calm/pushed recordings and the same checkpoint, initial
states, forces, 20-cycle reference configuration and 16-second horizon. For each
start, run two counterfactuals with the existing verified command-replay tool:
replay the 122 shoulder/arm muscle commands from the candidate's matched calm
walk, or replay all 600 torso/arm commands. Remaining muscles still receive
the same graph controller's live feedback. Preserve all complete falls and
verify the common unforced prefix exactly. This tests net closed-loop effects;
changed leg commands following the intervention prevent isolated attribution
to arm angular momentum alone. The existing successful recordings are reused.

Plot current horizontal momentum error, net/regional angular momentum, foot
loads, body height/upright and force. Compare conservatively qualified touchdown
timing and placement against each same-start calm recording. Existing touchdown
load and foot-origin fields carry the recorded solver sample's 2 ms lag; collision
clearance is recomputed from saved integration states without stepping physics.
Keep that distinction explicit, and do not call unmatched contacts extra steps.
Show gains and negative/neutral interventions. No teacher controls are involved.

This CPU diagnostic does not alter the running PPO endpoint or promote a model.
Run it only after the active project compute scope releases its lock, under a
bounded CPU supervisor. Preserve the candidate and retained baseline hashes.
