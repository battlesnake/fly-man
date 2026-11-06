# Saved common-student comparison

Build from completed fixed endpoints and their completed 500-case reviews only.
No simulation, actor inference, optimizer, checkpoint selection or new test starts.
Read the existing per-condition survival/cluster summaries. Paired differences
use the qualified source-cluster helper and identical case identities.
Keep each training seed and data dose separate; a single-seed comparison does
not establish an architectural advantage. Numerical invalids remain adverse
outcomes and are also counted separately. All metrics include the full case
matrix, regardless of which replays are selected.

For the compact viewer, select the first 30-second survivor case ID across the
requested models for each condition, if one exists, and the longest observed
physical-fall case across those models (case ID and run break ties). Also include
the first numerical-invalid case if present. For every chosen ID, include the
same case from every model. Thus the selection shows matched success/failure
examples, not a representative random sample. Save this selection rule and
source hashes in the build receipt. Preserve the complete fall tails.

Use the existing wide/chase/orbit camera viewer with optional saved-mechanics
overlays and clickable timelines. Actual force vectors are shown at 0.006 m/N.
All arrow origins are approximate display anchors: the recorded humerus marker
for arm loads and sternum marker for thorax loads. Native body wrenches act at
the body centre of mass. No position or force is fabricated in the recording. Current COM/velocity/momentum and
toe/heel collision clearances come from saved diagnostics. Foot loads are the
previous interval's final solver sample, 2 ms before the displayed state; the
initial frame has no load sample. Green foot markers mean load >30 N for display,
not a reconstructed support polygon or a recovery criterion.

Build and plot under bounded CPU AIRA (2 GiB, 300/330/360 s), then check the actual
clip count, camera controls, playback and selected full-fall screenshots in a
software browser. Also check force/COM overlays on an actually nonzero-force
frame. Preserve any failure and do not count a browser check as visual acceptance
until the screenshots have been inspected. No hardware rendering is required.
