"""Offline centroidal timing audit on actual saved GPU solver states; CPU only."""
import argparse
import json
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
from human_fly.centroidal import segment_momentum
from human_fly.measurements import AlignedBalanceSampler
from human_fly.stage0 import load_components,sha256
from scripts.mjwarp_tools import load_warp
from scripts.probe_warp_batch import all_arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    wp,mjw,versions=load_warp('cpu')
    env,norm,_,_=load_components('zero',False,20,'full');base=env.unwrapped;m=base.model
    sampler=AlignedBalanceSampler(base);bodies=np.flatnonzero(m.body_mass>0)
    results=[]
    try:
        for label in ('four','sixteen'):
            source=Path(f'artifacts/verification/warp-batch-{label}-20261102')
            report=json.loads((source/'report.json').read_text());assert report['passed']
            snapshot=source/'final-warp-arrays.npz';assert sha256(snapshot)==report['final_warp_arrays_sha256']
            env.reset(seed=report['records'][0]['seed'])
            data=mjw.put_data(m,base.data,nworld=report['worlds'],nconmax=128,njmax=512)
            with np.load(snapshot) as archive:
                arrays=dict(all_arrays(data,wp));assert arrays.keys()==set(archive.files)
                for name,dest in arrays.items():
                    dest.assign(archive[name]);np.testing.assert_array_equal(dest.numpy(),archive[name])
            for world in range(report['worlds']):
                mjw.get_data_into(base.data,m,data,world_id=world)
                initial={key:getattr(base.data,key).copy() for key in ('qpos','qvel','act','cvel','xpos','xipos','qacc_warmstart')}
                # Independent segment reconstruction of the preceding solver cache.
                rotations=base.data.ximat[bodies].reshape(-1,3,3)
                inertia=np.einsum('nij,nj,nkj->nik',rotations,m.body_inertia[bodies],rotations)
                angular=base.data.cvel[bodies,:3]
                velocity=base.data.cvel[bodies,3:]+np.cross(angular,
                    base.data.xipos[bodies]-base.data.subtree_com[m.body_rootid[bodies]])
                independent=segment_momentum(m.body_mass[bodies],base.data.xipos[bodies],velocity,angular,inertia)
                state=sampler.sample()
                for key,value in initial.items():np.testing.assert_array_equal(getattr(base.data,key),value)
                errors={key:float(np.max(np.abs(independent[ours]-state['solver_state'][theirs])))
                    for key,ours,theirs in (('com_m','com','com_world'),('linear_kg_m_s','linear_momentum','linear_momentum_kg_m_s'),
                                            ('angular_kg_m2_s','angular_momentum','angular_momentum_kg_m2_s'))}
                assert max(errors.values())<.001,errors
                np.testing.assert_allclose(sum(np.asarray(v) for v in state['angular_by_region_kg_m2_s'].values()),
                                           state['whole_body_angular_momentum'],atol=1e-9)
                state['measurement_version']='gpu-state-cpu-kinematics-v1'
                state['contact_solver']['scope']='Actual saved GPU constraint forces decoded on CPU, without any native forward solve or integration.'
                result={'batch':label,'world':world,'seed':report['records'][world]['seed'],
                    'independent_solver_centroidal_max_errors':errors,'source_caches_preserved_exact':True,
                    'last_substep_linear_impulse_residual_Ns':state['last_substep_momentum_residual_Ns'],
                    'physical_fall':report['falls'][world],'measurement':state}
                results.append(result)
            del data
        (args.output/'measurements.json').write_text(json.dumps(results)+'\n')
        report={'passed':True,'versions':versions,'states':len(results),
            'maximum_last_substep_linear_impulse_residual_Ns':float(np.max(np.abs([r['last_substep_linear_impulse_residual_Ns'] for r in results]))),
            'max_independent_solver_centroidal_errors':{key:max(r['independent_solver_centroidal_max_errors'][key] for r in results)
                for key in ('com_m','linear_kg_m_s','angular_kg_m2_s')},
            'source_hashes':{label:sha256(Path(f'artifacts/verification/warp-batch-{label}-20261102/final-warp-arrays.npz')) for label in ('four','sixteen')},
            'elapsed_seconds':time.perf_counter()-started,
            'scope':'Saved final GPU states, including falls. CPU kinematics and actual copied GPU solver forces; no dynamics/inference/learning. Momentum residual is measured, not an acceptance threshold or full trajectory timing qualification.'}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        for file in (__file__,'human_fly/measurements.py','human_fly/centroidal.py'):shutil.copy2(file,args.output/Path(file).name)
        print(json.dumps(report),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
