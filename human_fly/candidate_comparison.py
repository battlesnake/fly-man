"""Rebase two verified development comparisons onto a learned initializer."""
from statistics import mean


def compare_candidates(initializer, candidate):
    """Reuse paired evidence only when both share the exact original baseline."""
    for source in (initializer,candidate):
        if not source.get('matched_starts_assets_and_forces_verified'):
            raise ValueError('Require verified matched native comparisons')
    for key in ('baseline_checkpoint_sha256','development_seeds'):
        if initializer[key]!=candidate[key]:raise ValueError('Different comparison provenance: '+key)
    scenarios=set(initializer['comparisons'])
    if scenarios!=set(candidate['comparisons']):raise ValueError('Different scenario sets')
    seeds=initializer['development_seeds']
    if len(seeds)!=len(set(seeds)):raise ValueError('Repeated development seed')
    fields=('prefall_seconds','valid_survivor','invalid','recovery','motion')
    comparisons={}
    for scenario in initializer['comparisons']:
        indexed=[]
        for source in (initializer,candidate):
            values=source['comparisons'][scenario]['pairs']
            by_seed={row['seed']:row for row in values}
            if len(by_seed)!=len(values) or set(by_seed)!=set(seeds):
                raise ValueError('Incomplete or repeated paired starts')
            indexed.append(by_seed)
        pairs=[]
        for seed in seeds:
            old,new=[rows[seed] for rows in indexed]
            for field in fields:
                if old['baseline_'+field]!=new['baseline_'+field]:
                    raise ValueError('Shared baseline evidence changed: '+field)
            pair={'seed':seed}
            for field in fields:
                pair['baseline_'+field]=old['candidate_'+field]
                pair['candidate_'+field]=new['candidate_'+field]
            pairs.append(pair)
        comparisons[scenario]={'pairs':pairs,
            'baseline_survivors':sum(p['baseline_valid_survivor'] for p in pairs),
            'candidate_survivors':sum(p['candidate_valid_survivor'] for p in pairs),
            'candidate_invalid':sum(p['candidate_invalid'] for p in pairs),
            'lost_survivor_seeds':[p['seed'] for p in pairs if p['baseline_valid_survivor'] and not p['candidate_valid_survivor']],
            'mean_paired_prefall_gain_seconds':mean(p['candidate_prefall_seconds']-p['baseline_prefall_seconds'] for p in pairs)}
    return {'comparisons':comparisons,'development_seeds':seeds,
        'baseline_checkpoint_sha256':initializer['checkpoint_sha256'],
        'checkpoint_sha256':candidate['checkpoint_sha256'],
        'shared_original_baseline_sha256':initializer['baseline_checkpoint_sha256'],
        'scope':'Reused verified native development comparisons against a shared original baseline; no new physical trials.'}
