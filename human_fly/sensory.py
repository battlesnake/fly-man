"""Versioned measured body feedback for the graph's sensory interface."""
import numpy as np
from human_fly.biomechanics import FEATURE_SIZE, critic_features

BALANCE_ACTOR_VERSION = 'centroidal-actor-v1'
IMPACT_ACTOR_VERSION = 'centroidal-impact-actor-v1'
IMPACT_READOUT_VERSION = 'graph-impact-readout-v1'
STABILITY_READOUT_VERSION = 'graph-stability-readout-v1'
COORDINATE_READOUT_VERSION = 'graph-coordinate-readout-v1'
MECHANICAL_READOUT_VERSION = 'graph-mechanical-coordinate-v1'
READOUT_VERSIONS = (IMPACT_READOUT_VERSION, STABILITY_READOUT_VERSION, COORDINATE_READOUT_VERSION, MECHANICAL_READOUT_VERSION)


def validate_balance_version(version):
    if version not in (None, BALANCE_ACTOR_VERSION, IMPACT_ACTOR_VERSION, *READOUT_VERSIONS):
        raise ValueError('Unsupported actor balance-feature version')
    return version


def actor_feature_size(version):
    validate_balance_version(version)
    if version == MECHANICAL_READOUT_VERSION:
        return 44  # Original impact cue followed by 43 measured mechanical inputs.
    return 1 if version in READOUT_VERSIONS else FEATURE_SIZE if version else 0


def uses_impact_cue(version):
    validate_balance_version(version)
    return version in (IMPACT_ACTOR_VERSION, *READOUT_VERSIONS)


def validate_recorded_features(metrics, policy_config, requested_aligned=False):
    """A balance actor always records aligned measurements, even without a flag."""
    version = validate_balance_version(policy_config.get('balance_feature_version'))
    if metrics.get('actor_balance_feature_version') != version:
        raise ValueError('Recorded actor feature version differs from checkpoint')
    if bool(metrics.get('aligned_measurement_version')) != bool(requested_aligned or version):
        raise ValueError('Recorded aligned-measurement mode differs from requested evaluation')
    if version and (metrics.get('aligned_measurement_version') != 'aligned-centroidal-v1'
                    or metrics.get('policy_observation_count') != policy_config['observation_dim']):
        raise ValueError('Recorded balance observation dimensions or measurement version differ')
    if uses_impact_cue(version):
        from human_fly.impact import IMPACT_CUE_VERSION
        if metrics.get('external_force_cue_version')!=IMPACT_CUE_VERSION:
            raise ValueError('Impact actor requires explicitly recorded external-force cue provenance')
    if version==MECHANICAL_READOUT_VERSION and metrics.get('mechanical_feature_version')!='foot-centroidal-input-v1':
        raise ValueError('Mechanical actor requires measured-foot input provenance')


def append_balance_observation(normalized, state, version, base_size=3601, *, impact_gate=None, mechanical_feedback=None):
    validate_balance_version(version)
    if version is None:
        return normalized
    normalized = np.asarray(normalized, dtype=np.float32)
    if normalized.shape != (base_size,) or not np.isfinite(normalized).all():
        raise ValueError('Balance actor requires the unchanged normalized body observation')
    if state is None or state.get('measurement_version') != 'aligned-centroidal-v1':
        raise ValueError('Balance actor requires current, versioned native measurements')
    if uses_impact_cue(version):
        if impact_gate is None or not np.isfinite(impact_gate) or not 0<=impact_gate<=1:
            raise ValueError('Impact actor needs an explicit causal external-force trace')
    if version == MECHANICAL_READOUT_VERSION:
        features=np.asarray(mechanical_feedback,dtype=np.float32)
        if features.shape!=(43,) or not np.isfinite(features).all() or np.any(np.abs(features)>5):
            raise ValueError('Mechanical actor requires 43 measured and scaled current features')
        return np.concatenate([normalized,np.asarray([impact_gate],dtype=np.float32),features])
    if mechanical_feedback is not None:
        raise ValueError('Mechanical features require the separately versioned actor')
    if version in READOUT_VERSIONS:
        return np.concatenate([normalized, np.asarray([impact_gate], dtype=np.float32)])
    # These fixed-scale features are NOT passed through teacher normalization.
    features=critic_features(state)
    if version==IMPACT_ACTOR_VERSION:
        features=features*np.float32(impact_gate)
    return np.concatenate([normalized, features])
