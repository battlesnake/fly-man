"""Inspect pinned model geometry before exporting the Three.js representation."""
from collections import Counter
import json
import mujoco
import torch
from human_fly.stage0 import load_components

torch.set_num_threads(1)
env, normalizer, _, _ = load_components("zero", False)
env.reset(seed=102)
base = env.unwrapped
m, d = base.model, base.data
scene = mujoco.MjvScene(m, maxgeom=10000)
option = mujoco.MjvOption()
camera = mujoco.MjvCamera()
mujoco.mjv_updateScene(m, d, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
print(json.dumps({"nmesh":m.nmesh,"ngeom":m.ngeom,"nbody":m.nbody,"ntendon":m.ntendon,
 "mesh_vertices":len(m.mesh_vert),"mesh_faces":len(m.mesh_face),
 "model_geom_types":dict(Counter(int(x) for x in m.geom_type)),
 "model_geom_groups":dict(Counter(int(x) for x in m.geom_group)),
 "scene_types":dict(Counter(int(g.type) for g in scene.geoms[:scene.ngeom])),
 "scene_object_types":dict(Counter(int(g.objtype) for g in scene.geoms[:scene.ngeom])),
 "visible_meshes":[{"name":m.geom(g.objid).name,"objid":g.objid,"dataid":g.dataid,"size":g.size.tolist(),"rgba":g.rgba.tolist()} for g in scene.geoms[:scene.ngeom] if g.type==mujoco.mjtGeom.mjGEOM_MESH][:5],
 "tendon_geoms":[{"type":int(g.type),"objtype":int(g.objtype),"objid":g.objid,"size":g.size.tolist(),"rgba":g.rgba.tolist()} for g in scene.geoms[:scene.ngeom] if g.objtype==mujoco.mjtObj.mjOBJ_TENDON][:3]}))
normalizer.close()
