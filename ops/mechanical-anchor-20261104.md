# Measured mechanical preservation archive

After native zero-actor qualification, construct its future weak action-prior
archive from the existing4,006 stable rows in the sixteen calm training recordings
600–615. Source: `artifacts/fullbody/balance-actor-behavior-20261102/behavior-anchor.npz`.
This older zero sensory actor has the original300k motor path. With the impact
cue zero, the newly qualified e3ae00e9… mechanical actor has the same motor path.
Verify this correspondence rather than changing labels or collecting new calm runs.

Recover exactly the old row selection (every third frame in the stability band,
before fall minus.5s). Assert original observation prefixes/actions and all trace
hashes match the existing archive. Its stored aligned telemetry supplies the35
mechanical quantities. Restore only private MjData from each selected saved native
integration state, refresh private kinematics, and measure the8 toe/heel quantities
with the already qualified sampler. Append the actual43 scaled current features
after the original3601 observations and a verified zero force cue. Do not fill
mechanical inputs with zeros. No dynamics or policy evaluation trajectories.

Save the new3645-input archive and per-row source indices/measurement provenance.
Assert every current-state timestamp matches, every source external wrench is zero,
the original archive's4,006 actions are byte-identical, and sensing does not mutate
private integration state or the live environment. Verify the new initializer on
all rows in64-row batches using the previous archive compatibility limit1e-5 for
maximum absolute command difference (batch arithmetic differs from single-state
recording). Report actual MSE/max error; do not relax the limit. All weights stay
frozen. No actor learning, physical improvement, development/final starts or new
candidate selection occurs here.

CPU4GiB, bounded540/600s, AIRA and overnight cutoff. Retain any engineering failure
explicitly. The future collector/critic/prefix and actual optimizer/RNG resume
qualification remain separate prerequisites to a prospectively fixed endpoint.

## Actual outcome, 4 November 08:10

The initial 4 GiB request remained unadmitted for 438 seconds and was cancelled
after verifying supervisor ownership and that no output directory existed.
Its console and `artifacts/runtime/mechanical-anchor-queue-cancel-20261104.json`
are preserved. No work was lost or repeated. The same archive preparation ran
under `human-fly-mechanical-anchor-small-20261104`, 2 GiB, 360-second runtime /
420-second outer timeout. It completed normally in 239.54 script seconds /
243.31 admitted seconds, peak 1,998,924 KiB, zero GPU allocations.
The peak used about 95% of the cap; allow more headroom for future larger jobs.

All 4,006 rows pass with unchanged original actions and observation prefixes,
frozen policy, and no mutation of the live environment. Maximum command error
is 2.4437904e-6, below the unchanged 1e-5 criterion; mean command MSE is
3.4860220e-14. No dynamics steps or learned updates occurred.
Archive: `artifacts/verification/mechanical-anchor-20261104/behavior-anchor.npz`,
SHA 17d70bcb94a66a864ba4fd190dfb22ea11e251fb119613314ab9bd4d95f20893.
The report, source, prospective specification and per-row provenance are saved.
All 56 core source hashes still match native actor qualification.
