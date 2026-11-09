"""Rolling per-disturbance fall statistics from a ppo_finetune metrics.jsonl."""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1])]
window = int(sys.argv[2]) if len(sys.argv) > 2 else 25
for start in range(0, len(rows), window):
    chunk = rows[start:start+window]
    agg = {}
    for r in chunk:
        for k, g in r['episodes'].items():
            a = agg.setdefault(k, [0, 0, 0.])
            a[0] += g['n']; a[1] += g['fell']; a[2] += g['seconds']*g['n']
    text = ' '.join(f"{k}:{a[1]}/{a[0]}fell,{a[2]/a[0]:.1f}s" for k, a in sorted(agg.items()))
    last = chunk[-1]
    print(f"it {chunk[0]['iteration']:4d}-{last['iteration']:4d} steps {last['steps']:8d} diff {last['difficulty']:.2f} "
          f"r {sum(r['reward_per_step'] for r in chunk)/len(chunk):.3f} std {last['std']:.4f} kl {last['kl']:.4f} | {text}")
