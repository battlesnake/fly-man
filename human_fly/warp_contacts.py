"""Read actual Warp solver contacts; never solve native physics at a GPU pose."""
import numpy as np


class WarpContacts:
    def __init__(self,wp,mjw,model,data,pacer):
        self.wp=wp;self.mjw=mjw;self.model=model;self.data=data;self.pacer=pacer
        with pacer.block():
            self.ids=wp.array(np.arange(data.naconmax,dtype=np.int32),dtype=int)
            self.local=wp.zeros(data.naconmax,dtype=wp.spatial_vector)
            self.world=wp.zeros(data.naconmax,dtype=wp.spatial_vector)

    def sample(self):
        d=self.data
        with self.pacer.block():
            count=int(d.nacon.numpy()[0]);ids=d.contact.worldid.numpy()[:count]
        if count>0 and not np.all((ids>=0)&(ids<d.nworld)):
            raise ValueError('Measure only after collision rebuild, never reset contact holes')
        with self.pacer.block():
            self.local.zero_();self.world.zero_()
            self.mjw.contact_force(self.model,d,self.ids,False,self.local)
            self.mjw.contact_force(self.model,d,self.ids,True,self.world)
        with self.pacer.block():
            result={'worldid':ids,'geom':d.contact.geom.numpy()[:count],
                'position':d.contact.pos.numpy()[:count],'frame':d.contact.frame.numpy()[:count],
                'type':d.contact.type.numpy()[:count],'local_force_torque':self.local.numpy()[:count],
                'world_force_torque':self.world.numpy()[:count]}
        assert all(np.isfinite(v).all() for v in result.values())
        for start in (0,3):
            rotated=np.einsum('nij,ni->nj',result['frame'],result['local_force_torque'][:,start:start+3])
            np.testing.assert_allclose(rotated,result['world_force_torque'][:,start:start+3],rtol=2e-6,atol=.002)
        return result


def pack_contacts(samples):
    offsets=np.r_[0,np.cumsum([len(s['worldid']) for s in samples])]
    return {'contact_offsets':offsets,**{'contact_'+k:np.concatenate([s[k] for s in samples],axis=0)
                                        for k in samples[0]}}


def verify_native_decoder(m,mjw,data,sample,pacer):
    """Decode copied GPU constraint forces with mj_contactForce only, no solve."""
    import mujoco
    from mujoco_warp._src.types import ContactType
    results=[]
    for world in (0,min(1,data.nworld-1)):
        host=mujoco.MjData(m)
        with pacer.block():mjw.get_data_into(host,m,data,world_id=world)
        exported=int(ContactType.CONSTRAINT|ContactType.PASSIVE)
        ids=np.flatnonzero((sample['worldid']==world)&((sample['type']&exported)!=0))
        assert len(ids)==host.ncon
        errors=[]
        for i,j in enumerate(ids):
            local=np.zeros(6);mujoco.mj_contactForce(m,host,i,local)
            np.testing.assert_allclose(local,sample['local_force_torque'][j],rtol=1e-5,atol=.005)
            errors.append(float(np.max(np.abs(local-sample['local_force_torque'][j]))))
        results.append({'world':world,'contacts':int(host.ncon),'max_force_decode_error':max(errors,default=0.)})
    return {'passed':True,'worlds':results,
        'scope':'Same GPU solver forces decoded independently after copying; not native dynamics or momentum-balance verification.'}
