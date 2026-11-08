# GPU feature parity — 9 November

After the cache telemetry and actual four-world reset qualifications, check the
existing GPU observation/mechanics refresh adapters on four worlds drawn from
three saved engineering states. This is a new GPU-path check; passed CPU tensor
tests and native physics are not repeated. Zero integration, learned inference,
teacher queries or optimizer. No normalization or objective change.

Require native-derived normalized observations and six COM/momentum/upright/height
measurements to agree within the existing CPU tolerances (atol/rtol2e-5), exact
command suffixes and unchanged qpos/qvel/activation/time. Save full comparison
arrays before assertions so any mismatch remains auditable. Preserve failure,
do not loosen tolerances or replay automatically. Existing historical normalizer
is used only for this parity fixture, not a new training arm.

Use scripts.qualify_warp_observations with the same night-only runtime, opt-in
NVML call trace and three-second watchdog deadline. Warp1GB/Torch0.5GB allocators,
whole-device7GB watchdog/8GB cap, AIRA2GiB host/2GiB VRAM,180s runtime/210s AIRA/
600s absolute including queue. No daytime admission or Windows process launch.
Output artifacts/verification/warp-observation-parity-20261109; runtime prefix
artifacts/runtime/warp-observation-parity-20261109. No controller promotion or
pin/final-test changes. A pass still does not establish full collector throughput,
trajectory parity, large-world telemetry reliability or production learning.
