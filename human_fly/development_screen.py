"""Fixed physical screening gates; positive results still require broader evaluation."""
import json
from pathlib import Path
from human_fly.balance import stable


def screen(candidate, baseline):
    candidate,baseline=Path(candidate),Path(baseline)
    summaries=[json.loads((root/'summary.json').read_text()) for root in (baseline,candidate)]
    original,changed=summaries
    def survived(row): return row['trials']-row['falls']-row['invalid']
    calm=changed['calm'];sequence=changed['sequence-0.1']
    calm_pass=not calm['invalid'] and survived(calm)>=survived(original['calm']) and calm['mean_pre_fall_seconds']>=original['calm']['mean_pre_fall_seconds']-.25
    sequence_pass=not sequence['invalid'] and (survived(sequence)>survived(original['sequence-0.1']) or sequence['mean_pre_fall_seconds']>=original['sequence-0.1']['mean_pre_fall_seconds']+.5)
    def motion(root,scenario):
        velocities=[];bands=[]
        for file in (root/scenario).glob('seed-*/metrics.json'):
            m=json.loads(file.read_text());end=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
            rows=[r for r in json.loads((file.parent/'telemetry.json').read_text()) if r['time']<end]
            velocities.append(sum(r['balance']['com_velocity_world'][0] for r in rows)/len(rows))
            bands.append(sum(stable(r['balance']) for r in rows)/len(rows))
        return {'mean_episode_forward_speed':sum(velocities)/len(velocities),'mean_episode_stable_fraction':sum(bands)/len(bands)}
    motion_report={s:{'baseline':motion(baseline,s),'candidate':motion(candidate,s)} for s in changed}
    motion_pass=all(.75<=m['candidate']['mean_episode_forward_speed']<=1.25 and m['candidate']['mean_episode_stable_fraction']>=m['baseline']['mean_episode_stable_fraction']-.05 for m in motion_report.values())
    return {'baseline':{k:original[k] for k in changed},'candidate':changed,'calm_gate':calm_pass,'sequence_gate':sequence_pass,
            'motion_gate':motion_pass,'motion':motion_report,'screening_passed':calm_pass and sequence_pass and motion_pass}
