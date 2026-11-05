"""Export pinned meshes and recorded MuJoCo motion into a standalone Three.js page."""

import argparse
import base64
from datetime import datetime
import gzip
import html
import json
import os
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
import torch

from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import load_components, sha256, source_manifest


class PackedArrays:
    def __init__(self):
        self.parts, self.fields, self.length = [], {}, 0

    def add(self, name, array, dtype="<f4"):
        values = np.ascontiguousarray(array, dtype=dtype)
        self.fields[name] = {"offset": self.length, "length": values.size,
                             "shape": list(values.shape), "type": "u32" if dtype == "<u4" else "f32"}
        raw = values.tobytes()
        self.parts.append(raw)
        self.length += len(raw)
        return name

    def finish(self):
        raw = b"".join(self.parts)
        return {"fields": self.fields, "bytes": len(raw),
                "gzip": base64.b64encode(gzip.compress(raw, compresslevel=3, mtime=0)).decode()}


def geometry(model, scene):
    packed, meshes, geoms = PackedArrays(), {}, []
    for g in scene.geoms[:scene.ngeom]:
        if g.objtype != mujoco.mjtObj.mjOBJ_GEOM or g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        gid = g.objid
        common = {"name": model.geom(gid).name, "geom_id": int(gid), "body": int(model.geom_bodyid[gid]),
                  "position": model.geom_pos[gid].tolist(), "quaternion_wxyz": model.geom_quat[gid].tolist(),
                  "rgba": g.rgba.tolist(), "size": model.geom_size[gid].tolist()}
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[gid])
            if mid not in meshes:
                va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
                vertices, faces = model.mesh_vert[va:va + vn], model.mesh_face[fa:fa + fn]
                if faces.min() < 0 or faces.max() >= vn:
                    raise ValueError("Unexpected mesh face indexing")
                meshes[mid] = {"position": packed.add(f"v{mid}", vertices),
                               "index": packed.add(f"f{mid}", faces, "<u4")}
            common.update(type="mesh", mesh=mid)
        elif g.type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            common.update(type="capsule")
        else:
            raise ValueError(f"Unsupported visible geometry: {g.type}")
        geoms.append(common)
    return {"packed": packed.finish(), "meshes": meshes, "geoms": geoms,
            "parents": model.body_parentid.tolist(), "body_names": [model.body(i).name for i in range(model.nbody)]}


def export(args):
    if os.environ.get("HUMAN_FLY_DEVICE") != "cpu":
        raise ValueError("Export through the CPU runtime supervisor")
    torch.set_num_threads(1)
    started = time.perf_counter()
    selection = json.loads(args.runs.read_text())
    body_variant = getattr(args,'body','legs')
    hide_tendons = getattr(args,'hide_tendons',False)
    assets = source_manifest(body_variant)
    args.output.mkdir(parents=True, exist_ok=False)
    env, normalizer, _, _ = load_components("zero", False, variant=body_variant)
    base = env.unwrapped
    m, d = base.model, base.data
    scene = mujoco.MjvScene(m, maxgeom=10000)
    option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    if hide_tendons:
        option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    ghost = mujoco.MjData(m)
    results, geometry_data = [], None
    max_transform_error = max_float_error = 0.
    frame_total = 0
    try:
        for chosen in selection:
            episode = ROOT / chosen["path"]
            metrics = json.loads((episode / "metrics.json").read_text())
            original = json.loads((episode.parent / "manifest.json").read_text())
            if original.get('body_variant','legs') != body_variant:
                raise ValueError('A viewer export must use one explicit body variant')
            for key in ("msgym_commit", "body_commit"):
                if original[key] != assets[key]:
                    raise ValueError(f"Asset mismatch: {key}")
            env.reset(seed=metrics["seed"])
            bodies, references, muscles, offsets, probes = [], [], [], [0], []
            with np.load(episode / "traces.npz") as archive:
                pose_only = metrics.get('recording_format') == 'pose-only-backend-comparison-v1'
                keys = ['qpos','qvel','act','state_time','reference_target']
                if not pose_only:
                    keys.append('integration_state')
                if 'external_force' in archive:
                    keys += ['external_force','external_point']
                trace = {key:archive[key] for key in keys}
                if not pose_only and trace['integration_state'].shape[1] != mujoco.mj_stateSize(m,metrics['state_spec']):
                    raise ValueError('Recorded state dimensions differ from selected body')
                times = trace["state_time"].tolist()
                force_samples = None
                if "external_force" in trace:
                    force_samples = {"forces": trace["external_force"].copy(), "points": trace["external_point"].copy()}
                for i, recorded_time in enumerate(times):
                    if pose_only:
                        # Display actual backend qpos/qvel/activation without
                        # fabricating a resumable native integration-state vector.
                        for field in ('qpos','qvel','act'):
                            getattr(d,field)[:] = trace[field][i]
                        d.time = recorded_time
                    else:
                        mujoco.mj_setState(m, d, trace['integration_state'][i], metrics["state_spec"])
                    mujoco.mj_forward(m, d)
                    for field in ("qpos", "qvel", "act"):
                        np.testing.assert_array_equal(getattr(d, field), trace[field][i])
                    if abs(d.time - times[i]) > 1e-12:
                        raise AssertionError("Restored time differs")
                    mujoco.mjv_updateScene(m, d, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
                    if geometry_data is None:
                        geometry_data = geometry(m, scene)
                    body = np.concatenate([d.xpos, d.xquat], axis=1)
                    bodies.append(body.astype(np.float32))
                    max_float_error = max(max_float_error, float(np.abs(body - bodies[-1]).max()))
                    ghost.qpos[:] = trace["reference_target"][max(0, i - 1)]
                    mujoco.mj_forward(m, ghost)
                    references.append(ghost.xpos.astype(np.float32).copy())
                    segments = []
                    for g in scene.geoms[:scene.ngeom]:
                        if g.objtype == mujoco.mjtObj.mjOBJ_TENDON:
                            if g.type != mujoco.mjtGeom.mjGEOM_CAPSULE:
                                raise ValueError("Unexpected tendon rendering primitive")
                            axis = np.asarray(g.mat).reshape(3, 3)[:, 2] * g.size[2]
                            segments.append([*(g.pos - axis), *(g.pos + axis), g.size[0]])
                    muscles.append(np.asarray(segments, dtype=np.float32).reshape(-1, 7))
                    offsets.append(offsets[-1] + len(segments))
                    # Confirm local geometry composition against MuJoCo world transforms.
                    if i in (0, len(times) // 2, len(times) - 1):
                        sample = []
                        for geom_index, descriptor in enumerate(geometry_data["geoms"]):
                            gid = descriptor["geom_id"]
                            bid = int(m.geom_bodyid[gid])
                            rotation = np.empty(9)
                            mujoco.mju_quat2Mat(rotation, m.geom_quat[gid])
                            world = d.xmat[bid].reshape(3, 3) @ rotation.reshape(3, 3)
                            centre = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ m.geom_pos[gid]
                            error = max(np.abs(centre - d.geom_xpos[gid]).max(), np.abs(world - d.geom_xmat[gid].reshape(3, 3)).max())
                            max_transform_error = max(max_transform_error, float(error))
                            if descriptor["type"] == "mesh" and geom_index % 9 == 0:
                                mid = int(m.geom_dataid[gid])
                                vertex = m.mesh_vert[m.mesh_vertadr[mid]].astype(float)
                                sample.append({"geom":geom_index,"local":vertex.tolist(),
                                               "world":(d.geom_xpos[gid] + d.geom_xmat[gid].reshape(3, 3) @ vertex).tolist()})
                        probes.append({"frame":i,"vertices":sample})
            packed = PackedArrays()
            packed.add("bodies", bodies)
            packed.add("references", references)
            packed.add("muscles", np.concatenate(muscles))
            packed.add("muscle_offsets", offsets, "<u4")
            if force_samples is not None:
                for name, values in force_samples.items():
                    # Forces describe [t_i,t_i+dt); the final frame has no future force.
                    packed.add(name, np.concatenate([values, np.zeros((1, 2, 3))]))
            telemetry = json.loads((episode / "telemetry.json").read_text())
            failed = next((j for j, row in enumerate(telemetry) if j > 0 and row["pose_mae"] > .06), None)
            run = {**chosen, "metrics":metrics,"times":times,"telemetry":telemetry,
                   "packed":packed.finish(),"body_count":m.nbody,"pelvis":int(base.pelvis_id),
                   "max_muscles":max(np.diff(offsets)).item(),"threshold_frame":failed,
                   "trace_sha256":sha256(episode / "traces.npz"),"probes":probes}
            results.append(run)
            frame_total += len(times)
            print(json.dumps({"episode":chosen["path"],"frames":len(times),"packed_bytes":run["packed"]["bytes"],"gzip_base64_bytes":len(run["packed"]["gzip"])}), flush=True)
    finally:
        normalizer.close()
    # Compiled static scapula transforms differ from explicit composition by
    # about 9e-7 in rotation elements. Browser tests also compare actual native
    # sampled native world-space vertices at a 10-micrometre tolerance.
    if max_transform_error > 2e-6 or max_float_error > 1e-5:
        raise AssertionError(f"Geometry or float export tolerance exceeded: transform={max_transform_error}, float={max_float_error}")
    payload = {"geometry":geometry_data,"runs":results,"three_version":"0.180.0",
               "body_variant":body_variant,"tendons_hidden":hide_tendons}
    template = (ROOT / "web/viewer/index.html").read_text()
    review_page = getattr(args, 'review', None)
    if review_page is not None:
        template = template.replace('../review/index.html', html.escape(os.path.relpath(review_page, args.output), quote=True))
    elif body_variant == 'full':
        template = template.replace('../review/index.html','../fullbody-review/index.html')
    elif any(r["metrics"].get("diagnostic_continuation") for r in results):
        template = template.replace('../review/index.html', '../balance-review/index.html')
    bundle = (ROOT / "web/viewer/dist/viewer.js").read_text()
    page = template.replace("__RUN_DATA__", json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c"))
    page = page.replace("__VIEWER_BUNDLE__", bundle.replace("</script", "<\\/script"))
    (args.output / "index.html").write_text(page)
    sources = [Path(__file__), ROOT / "human_fly/runtime.py", args.runs,
               *[ROOT / f"web/viewer/{name}" for name in ("index.html", "viewer.js", "package.json", "package-lock.json")]]
    for source in sources:
        source = source.resolve()
        target = args.output / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(ROOT / "web/viewer/node_modules/three/LICENSE", args.output / "THREE-LICENSE.txt")
    report = {"created_at":datetime.now(ZONE).isoformat(),"frames":frame_total,"episodes":len(results),
              "html_bytes":(args.output / "index.html").stat().st_size,"elapsed_seconds":time.perf_counter()-started,
              "body_mesh_instances":sum(g["type"]=="mesh" for g in geometry_data["geoms"]),
              "body_variant":body_variant,
              "review_page":str(review_page) if review_page is not None else None,
              "max_local_to_world_transform_error":max_transform_error,"max_float32_pose_error":max_float_error,
              "restored_qpos_qvel_act":"bit-identical to traces for every exported frame",
              "motion":"recorded control-step poses, without policy or simulation stepping",
              "pose_only_episodes":sum(r['metrics'].get('recording_format')=='pose-only-backend-comparison-v1' for r in results),
              "pose_only_scope":"Explicit backend-comparison poses do not provide a resumable native or GPU integration state.",
              "tendons":"Hidden for a compact skeletal inspection export; physical muscle control unchanged" if hide_tendons else "MuJoCo visual capsule paths exported every frame; red colour is not neural activity",
              "reference":"body-origin skeleton for preceding action target; first frame uses first target",
              "assets":assets,"runs":[{k:r[k] for k in ("path","label","reason","trace_sha256")} for r in results],
              "source_hashes":{str(s.resolve().relative_to(ROOT)):sha256(s) for s in sources}}
    (args.output / "manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("assets","runs","source_hashes")}),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=ROOT / "configs/viewer-runs.json")
    parser.add_argument("--output",type=Path,default=ROOT / "artifacts/three-viewer")
    parser.add_argument("--body",choices=('legs','full'),default='legs')
    parser.add_argument("--hide-tendons",action='store_true')
    parser.add_argument("--review",type=Path,help="Local video/results page linked from this export")
    export(parser.parse_args())
