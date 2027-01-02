import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {drawSupportMap} from './support-map.js';
import flyHeadAsset from './fly-head-mesh.json';

const $=s=>document.querySelector(s);
async function unpack(packed){
  const decoded=atob(packed.gzip), compressed=new Uint8Array(decoded.length);
  for(let i=0;i<decoded.length;i++)compressed[i]=decoded.charCodeAt(i);
  const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buffer=await new Response(stream).arrayBuffer();
  if(buffer.byteLength!==packed.bytes)throw new Error('Recorded data length mismatch');
  return Object.fromEntries(Object.entries(packed.fields).map(([key,field])=>[key,new (field.type==='u32'?Uint32Array:Float32Array)(buffer,field.offset,field.length)]));
}

async function loadRunPayload(entry){
  if(entry.packed&&entry.telemetry)return;
  if(!entry.data_url)throw new Error(`Missing data_url for ${entry.slug||'run'}`);
  const resp=await fetch(entry.data_url);
  if(!resp.ok)throw new Error(`Failed to fetch ${entry.data_url}: ${resp.status}`);
  const buf=await resp.arrayBuffer(),u8=new Uint8Array(buf);
  let text;
  if(u8.length>=2&&u8[0]===0x1f&&u8[1]===0x8b){
    const stream=new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'));
    text=await new Response(stream).text();
  }else{text=new TextDecoder().decode(u8)}
  Object.assign(entry,JSON.parse(text));
}

async function main(){
  const data=JSON.parse($('#run-data').textContent);
  const geometryData=await unpack(data.geometry.packed);
  const canvas=$('#viewport');
  const renderer=new THREE.WebGLRenderer({canvas,antialias:false,powerPreference:'low-power',preserveDrawingBuffer:false});
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.35;
  const scene=new THREE.Scene();scene.background=new THREE.Color('#111e28');scene.fog=new THREE.Fog('#111e28',18,65);
  const camera=new THREE.PerspectiveCamera(40,1,.03,250);camera.up.set(0,0,1);
  const controls=new OrbitControls(camera,canvas);controls.enableDamping=false;controls.minDistance=.6;controls.maxDistance=100;
  controls.maxPolarAngle=Math.PI*.49;
  const hemisphere=new THREE.HemisphereLight(0xe4f3ff,0x34414a,2.2);hemisphere.position.set(0,0,4);scene.add(hemisphere);
  const key=new THREE.DirectionalLight(0xffe7c9,3.5);key.position.set(3,-4,6);scene.add(key);
  const fill=new THREE.DirectionalLight(0xaed9ed,1.5);fill.position.set(-3,3,3);scene.add(fill);
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(160,160),new THREE.MeshStandardMaterial({color:0x0d1b25,roughness:1}));
  floor.position.z=-.02;scene.add(floor);
  const grid=new THREE.GridHelper(120,120,0x476472,0x344f5e);grid.rotation.x=Math.PI/2;grid.position.z=.002;scene.add(grid);
  const bodies=data.geometry.body_names.map(()=>{const body=new THREE.Group();scene.add(body);return body});
  const meshGeometry=new Map();
  for(const [id,fields] of Object.entries(data.geometry.meshes)){
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(geometryData[fields.position],3));
    geometry.setIndex(new THREE.BufferAttribute(geometryData[fields.index],1));geometry.computeVertexNormals();geometry.computeBoundingSphere();meshGeometry.set(Number(id),geometry);
  }
  const objects=[];
  const materialCache=new Map();
  const skullMeshes=[];
  const headNeckIdx=data.geometry.body_names.indexOf('head_neck');
  for(const descriptor of data.geometry.geoms){
    let geometry;
    if(descriptor.type==='mesh')geometry=meshGeometry.get(descriptor.mesh);
    else {geometry=new THREE.CapsuleGeometry(descriptor.size[0],descriptor.size[1]*2,4,8);geometry.rotateX(Math.PI/2)}
    const key=descriptor.rgba.join(',');
    if(!materialCache.has(key))materialCache.set(key,new THREE.MeshStandardMaterial({color:new THREE.Color().setRGB(...descriptor.rgba.slice(0,3)),roughness:.68,metalness:0,opacity:descriptor.rgba[3],transparent:descriptor.rgba[3]<1}));
    const object=new THREE.Mesh(geometry,materialCache.get(key));object.name=descriptor.name;object.position.fromArray(descriptor.position);
    const q=descriptor.quaternion_wxyz;object.quaternion.set(q[1],q[2],q[3],q[0]);bodies[descriptor.body].add(object);objects.push(object);
    if(descriptor.body===headNeckIdx&&(descriptor.name==='skull'||descriptor.name==='jaw'))skullMeshes.push(object);
  }
  async function buildFlyBodyHead(){
    const group=new THREE.Group();group.visible=false;
    const unpacked=await unpack(flyHeadAsset.packed);
    const eyeCanvas=document.createElement('canvas');eyeCanvas.width=256;eyeCanvas.height=256;
    const ectx=eyeCanvas.getContext('2d');
    ectx.fillStyle='#4a0604';ectx.fillRect(0,0,256,256);
    const stepX=24,stepY=21;
    for(let row=-1;row<=13;row++){
      for(let col=-1;col<=11;col++){
        const cx=col*stepX+(row&1?stepX*.5:0),cy=row*stepY;
        const grad=ectx.createRadialGradient(cx-2.6,cy-2.6,1.2,cx,cy,9.8);
        grad.addColorStop(0,'#ff7763');grad.addColorStop(.45,'#d41c13');grad.addColorStop(1,'#3b0403');
        ectx.fillStyle=grad;ectx.beginPath();ectx.arc(cx,cy,9.4,0,Math.PI*2);ectx.fill();
      }
    }
    const eyeTex=new THREE.CanvasTexture(eyeCanvas);
    eyeTex.wrapS=THREE.RepeatWrapping;eyeTex.wrapT=THREE.RepeatWrapping;eyeTex.repeat.set(14,14);
    eyeTex.colorSpace=THREE.SRGBColorSpace;
    const chitinCanvas=document.createElement('canvas');chitinCanvas.width=256;chitinCanvas.height=256;
    const cctx=chitinCanvas.getContext('2d');
    cctx.fillStyle='#c98234';cctx.fillRect(0,0,256,256);
    for(let i=0;i<1800;i++){
      const x=((i*73)%256),y=((i*139)%256),r=1+(i%4);
      cctx.fillStyle=i%3===0?'rgba(255,214,145,0.14)':i%3===1?'rgba(95,48,14,0.16)':'rgba(218,148,68,0.12)';
      cctx.beginPath();cctx.arc(x,y,r,0,Math.PI*2);cctx.fill();
    }
    const chitinTex=new THREE.CanvasTexture(chitinCanvas);
    chitinTex.wrapS=THREE.RepeatWrapping;chitinTex.wrapT=THREE.RepeatWrapping;chitinTex.repeat.set(5,5);
    chitinTex.colorSpace=THREE.SRGBColorSpace;
    const materials={
      eyes:new THREE.MeshStandardMaterial({color:0xffffff,map:eyeTex,bumpMap:eyeTex,bumpScale:.0035,roughness:.20,metalness:.14,emissive:0x300503,emissiveIntensity:.65,side:THREE.DoubleSide}),
      body:new THREE.MeshStandardMaterial({color:0xffe4bd,map:chitinTex,bumpMap:chitinTex,bumpScale:.0018,roughness:.44,metalness:.06,side:THREE.DoubleSide}),
      ocelli:new THREE.MeshStandardMaterial({color:0xc23814,emissive:0x3b0b02,roughness:.16,metalness:.12,side:THREE.DoubleSide}),
      bristles:new THREE.MeshStandardMaterial({color:0x1a110b,roughness:.38,metalness:.08,side:THREE.DoubleSide}),
      labrum:new THREE.MeshStandardMaterial({color:0xd9aa6c,map:chitinTex,roughness:.50,metalness:.04,side:THREE.DoubleSide}),
    };
    for(const bucket of flyHeadAsset.groups){
      const geom=new THREE.BufferGeometry();
      geom.setAttribute('position',new THREE.BufferAttribute(unpacked[bucket.pos],3));
      geom.setAttribute('uv',new THREE.BufferAttribute(unpacked[bucket.uv],2));
      geom.setIndex(new THREE.BufferAttribute(unpacked[bucket.index],1));
      geom.computeVertexNormals();geom.computeBoundingSphere();
      const mesh=new THREE.Mesh(geom,materials[bucket.name]||materials.body);
      mesh.name=`fly_${bucket.name}`;
      group.add(mesh);
    }
    return group;
  }
  const flyHeadGroup=headNeckIdx>=0?await buildFlyBodyHead():null;
  if(flyHeadGroup)bodies[headNeckIdx].add(flyHeadGroup);
  function buildFlySwatter(){
    const root=new THREE.Group();root.visible=false;
    const pivot=new THREE.Group();pivot.position.set(0,-.78,0);root.add(pivot);
    const mkMat=(color,roughness,extra={})=>new THREE.MeshStandardMaterial({color,roughness,metalness:.08,transparent:true,opacity:1,...extra});
    const redMat=mkMat(0xe63946,.35),shaftMat=mkMat(0xc5d0d8,.42),gripMat=mkMat(0x263038,.78);
    const dotMat=mkMat(0xffef9f,.2,{emissive:0xff9f1c,emissiveIntensity:.95,metalness:0,side:THREE.DoubleSide});
    const ringMat=mkMat(0xffd166,.25,{emissive:0xffd166,emissiveIntensity:.7});
    const spikeMat=mkMat(0xff6b6b,.3,{emissive:0xff5a5f,emissiveIntensity:.5});
    const mats=[redMat,shaftMat,gripMat,dotMat,ringMat,spikeMat];
    const grip=new THREE.Mesh(new THREE.CylinderGeometry(.015,.018,.24,12),gripMat);grip.position.set(0,.12,-.018);pivot.add(grip);
    const loop=new THREE.Mesh(new THREE.TorusGeometry(.019,.0045,8,14),gripMat);loop.position.set(0,-.012,-.018);pivot.add(loop);
    const shaft=new THREE.Mesh(new THREE.CylinderGeometry(.007,.010,.44,10),shaftMat);shaft.position.set(0,.44,-.018);pivot.add(shaft);
    const gusset=new THREE.Mesh(new THREE.BoxGeometry(.05,.042,.015),redMat);gusset.position.set(0,.63,-.016);pivot.add(gusset);
    const pw=.24,ph=.28,pz=-.015,py=.78,border=.016;
    const topBar=new THREE.Mesh(new THREE.BoxGeometry(pw,border,.014),redMat);topBar.position.set(0,py+ph/2-border/2,pz);pivot.add(topBar);
    const botBar=new THREE.Mesh(new THREE.BoxGeometry(pw,border,.014),redMat);botBar.position.set(0,py-ph/2+border/2,pz);pivot.add(botBar);
    for(const sx of [-1,1]){
      const sideBar=new THREE.Mesh(new THREE.BoxGeometry(border,ph,.014),redMat);sideBar.position.set(sx*(pw/2-border/2),py,pz);pivot.add(sideBar);
    }
    for(let i=1;i<=7;i++){
      const ribV=new THREE.Mesh(new THREE.BoxGeometry(.005,ph-border,.009),redMat);
      ribV.position.set(-pw/2+i*(pw/8),py,pz);pivot.add(ribV);
    }
    for(let j=1;j<=8;j++){
      const ribH=new THREE.Mesh(new THREE.BoxGeometry(pw-border,.005,.009),redMat);
      ribH.position.set(0,py-ph/2+j*(ph/9),pz);pivot.add(ribH);
    }
    const burst=new THREE.Group();burst.visible=false;root.add(burst);
    const dot=new THREE.Mesh(new THREE.CircleGeometry(.045,20),dotMat);dot.position.z=.005;burst.add(dot);
    const ring=new THREE.Mesh(new THREE.TorusGeometry(.11,.012,10,24),ringMat);ring.position.z=.006;burst.add(ring);
    for(let i=0;i<8;i++){
      const ang=i*Math.PI/4,spike=new THREE.Mesh(new THREE.ConeGeometry(.016,.065,6),spikeMat);
      spike.position.set(Math.cos(ang)*.155,Math.sin(ang)*.155,.006);spike.rotation.z=ang-Math.PI/2;burst.add(spike);
    }
    return {root,pivot,burst,mats,dotMat,ringMat,spikeMat};
  }
  const swatter=buildFlySwatter();scene.add(swatter.root);
  const maxMuscles=Math.max(...data.runs.map(r=>r.max_muscles));
  const cylinderGeometry=new THREE.CylinderGeometry(1,1,2,8,1);cylinderGeometry.rotateX(Math.PI/2);
  const muscleMaterial=new THREE.MeshStandardMaterial({color:0xb83c40,roughness:.65});
  const cylinders=new THREE.InstancedMesh(cylinderGeometry,muscleMaterial,maxMuscles);
  const caps=new THREE.InstancedMesh(new THREE.SphereGeometry(1,8,5),muscleMaterial,maxMuscles*2);
  cylinders.frustumCulled=false;caps.frustumCulled=false;cylinders.instanceMatrix.setUsage(THREE.DynamicDrawUsage);caps.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  scene.add(cylinders,caps);
  const referenceGeometry=new THREE.BufferGeometry();const referenceVertices=new Float32Array((bodies.length-1)*6);
  referenceGeometry.setAttribute('position',new THREE.BufferAttribute(referenceVertices,3));
  const reference=new THREE.LineSegments(referenceGeometry,new THREE.LineBasicMaterial({color:0xf2bf78,transparent:true,opacity:.8,depthTest:false}));reference.frustumCulled=false;reference.renderOrder=2;scene.add(reference);
  const trail=new THREE.Line(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:0x65aeac,transparent:true,opacity:.65}));scene.add(trail);
  const forceArrow=new THREE.ArrowHelper(new THREE.Vector3(0,1,0),new THREE.Vector3(),.9,0xffc875,.17,.09);scene.add(forceArrow);
  const windArrow=new THREE.ArrowHelper(new THREE.Vector3(0,1,0),new THREE.Vector3(),.5,0x69d9ee,.1,.05);scene.add(windArrow);
  const obstacleGroup=new THREE.Group();scene.add(obstacleGroup);
  let dynamicRollers=[],dynamicLooseRocks=[],mineFlashes=[],sarlaccVisuals=[],surfaceVisuals=[],wallMeshes=[];
  function clearObstacles(){
    const mats=new Set();
    obstacleGroup.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material){for(const m of Array.isArray(o.material)?o.material:[o.material])mats.add(m)}});
    mats.forEach(m=>m.dispose());obstacleGroup.clear();dynamicRollers=[];dynamicLooseRocks=[];mineFlashes=[];sarlaccVisuals=[];surfaceVisuals=[];wallMeshes=[];
    floor.position.z=-.02;grid.visible=true;
  }
  function populateObstacles(obs){
    clearObstacles();if(!obs)return;
    const hasPits=Array.isArray(obs.pits)&&obs.pits.length>0;
    if(hasPits){floor.position.z=-8.4;grid.visible=false}
    for(const wp of obs.waypoints||[]){
      const ring=new THREE.Mesh(new THREE.RingGeometry(.45,.62,32),new THREE.MeshBasicMaterial({color:0x4ce4cb,side:THREE.DoubleSide,transparent:true,opacity:.78}));
      ring.position.set(wp.x,wp.y,.016);obstacleGroup.add(ring);
      const pole=new THREE.Mesh(new THREE.CylinderGeometry(.035,.035,1.8,12),new THREE.MeshStandardMaterial({color:0x4ce4cb,emissive:0x1b665d,transparent:true,opacity:.45}));
      pole.rotation.x=Math.PI/2;pole.position.set(wp.x,wp.y,.90);obstacleGroup.add(pole);
      const orb=new THREE.Mesh(new THREE.SphereGeometry(.11,14,10),new THREE.MeshStandardMaterial({color:0x7ff5df,emissive:0x278a78,roughness:.3}));
      orb.position.set(wp.x,wp.y,1.82);obstacleGroup.add(orb);
    }
    for(const p of obs.pillars||[]){
      const r=p.radius||.45,h=p.height||2.0;
      const body=new THREE.Mesh(new THREE.CylinderGeometry(r,r,h,28),new THREE.MeshStandardMaterial({color:0xe0583c,roughness:.45,metalness:.1,transparent:true,opacity:.85}));
      body.rotation.x=Math.PI/2;body.position.set(p.x,p.y,h/2);body.castShadow=true;body.receiveShadow=true;obstacleGroup.add(body);
      const cap=new THREE.Mesh(new THREE.CylinderGeometry(r*1.03,r*1.03,.08,28),new THREE.MeshStandardMaterial({color:0x27353f,roughness:.6}));
      cap.rotation.x=Math.PI/2;cap.position.set(p.x,p.y,h-.04);obstacleGroup.add(cap);
      const ring=new THREE.Mesh(new THREE.RingGeometry(r,r+.14,32),new THREE.MeshBasicMaterial({color:0xff9a62,side:THREE.DoubleSide,transparent:true,opacity:.82}));
      ring.position.set(p.x,p.y,.014);obstacleGroup.add(ring);
    }
    for(const wl of obs.walls||[]){
      const sx=wl.size_x||3.0,sy=wl.size_y||.26,sz=wl.size_z||1.8;
      const g=new THREE.Group();g.position.set(wl.x,wl.y,0);g.rotation.z=wl.yaw||0;
      const wMat=new THREE.MeshStandardMaterial({color:0x4b5c6b,roughness:.72,metalness:.14,transparent:true,opacity:1});
      const body=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),wMat);
      body.position.set(0,0,sz/2);body.castShadow=true;body.receiveShadow=true;g.add(body);
      const cMat=new THREE.MeshStandardMaterial({color:0x27353f,roughness:.55,metalness:.25,transparent:true,opacity:1});
      const cap=new THREE.Mesh(new THREE.BoxGeometry(sx+.03,sy+.04,.07),cMat);
      cap.position.set(0,0,sz+.03);g.add(cap);
      obstacleGroup.add(g);
      wallMeshes.push({group:g,mats:[wMat,cMat],x:wl.x,y:wl.y,yaw:wl.yaw||0,hx:sx*.5,hy:sy*.5,hz:sz});
    }
    for(const rp of obs.ramps||[]){
      const sx=rp.size_x||1.44,sy=rp.size_y||3.30,sz=rp.size_z||.40;
      const pt=rp.pitch||0,rl=rp.roll||0,zt=rp.z_top!=null?rp.z_top:.10;
      const denom=Math.max(.5,Math.cos(pt)*Math.cos(rl));
      const mesh=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),new THREE.MeshStandardMaterial({color:0x557b64,roughness:.84,metalness:.06}));
      mesh.position.set(rp.x,rp.y,zt-(sz*.5)/denom);
      mesh.rotation.order='ZYX';mesh.rotation.set(rl,pt,rp.yaw||0);
      mesh.castShadow=true;mesh.receiveShadow=true;obstacleGroup.add(mesh);
    }
    for(const b of obs.low_bars||[]){
      const g=new THREE.Group();g.position.set(b.x,b.y,0);g.rotation.z=b.yaw||0;
      const bz=b.bar_bottom_z||1.56,w=b.width_y||2.4,dx=b.depth_x||.22,postH=bz+.22,halfW=w/2+.06;
      const postMat=new THREE.MeshStandardMaterial({color:0x2c3e4a,roughness:.5,metalness:.4});
      for(const sy of [-1,1]){
        const post=new THREE.Mesh(new THREE.CylinderGeometry(.055,.055,postH,16),postMat);
        post.rotation.x=Math.PI/2;post.position.set(0,sy*halfW,postH/2);post.castShadow=true;g.add(post);
      }
      const bar=new THREE.Mesh(new THREE.BoxGeometry(dx,w+.14,.12),new THREE.MeshStandardMaterial({color:0xf2b738,roughness:.35,metalness:.15}));
      bar.position.set(0,0,bz+.06);bar.castShadow=true;g.add(bar);
      const strip=new THREE.Mesh(new THREE.BoxGeometry(dx+.02,w+.16,.025),new THREE.MeshStandardMaterial({color:0xeb4438,emissive:0x661111,roughness:.3}));
      strip.position.set(0,0,bz+.012);g.add(strip);
      if(b.lower_bar_top_z!=null&&b.lower_bar_top_z>0){
        const lz=b.lower_bar_top_z,lh=lz,lCenter=lz/2;
        const lbar=new THREE.Mesh(new THREE.BoxGeometry(dx,w+.14,lh),new THREE.MeshStandardMaterial({color:0xf27c38,roughness:.35,metalness:.15}));
        lbar.position.set(0,0,lCenter);lbar.castShadow=true;g.add(lbar);
        const lstrip=new THREE.Mesh(new THREE.BoxGeometry(dx+.02,w+.16,.025),new THREE.MeshStandardMaterial({color:0xeb4438,emissive:0x661111,roughness:.3}));
        lstrip.position.set(0,0,lz-.012);g.add(lstrip);
        const slotMat=new THREE.MeshBasicMaterial({color:0x4ce4cb,side:THREE.DoubleSide,transparent:true,opacity:.22});
        for(const sy of [-1,1]){
          const guide=new THREE.Mesh(new THREE.PlaneGeometry(.05,Math.max(.1,bz-lz)),slotMat);
          guide.rotation.y=Math.PI/2;guide.position.set(0,sy*halfW,(bz+lz)/2);g.add(guide);
        }
      }
      const shadow=new THREE.Mesh(new THREE.PlaneGeometry(dx,w),new THREE.MeshBasicMaterial({color:0xf2b738,side:THREE.DoubleSide,transparent:true,opacity:.28}));
      shadow.position.set(0,0,.012);g.add(shadow);
      obstacleGroup.add(g);
    }
    for(const st of obs.steps||[]){
      const sx=st.size_x||1.10,sy=st.size_y||2.80,sz=st.size_z||.08,zt=st.z_top!=null?st.z_top:sz;
      const g=new THREE.Group();g.position.set(st.x,st.y,0);g.rotation.z=st.yaw||0;
      const slab=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),new THREE.MeshStandardMaterial({color:0x385161,roughness:.7,metalness:.1}));
      slab.position.set(0,0,zt-sz/2);slab.castShadow=true;slab.receiveShadow=true;g.add(slab);
      const edge=new THREE.Mesh(new THREE.BoxGeometry(sx+.01,sy+.01,.014),new THREE.MeshStandardMaterial({color:0x6de3cb,emissive:0x17473e,roughness:.4}));
      edge.position.set(0,0,zt-.004);g.add(edge);
      obstacleGroup.add(g);
    }
    for(const db of obs.debris||[]){
      const sx=db.size_x||.22,sy=db.size_y||1.20,sz=db.size_z||.09;
      const g=new THREE.Group();g.position.set(db.x,db.y,0);g.rotation.z=db.yaw||0;
      const blk=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),new THREE.MeshStandardMaterial({color:0xc97b36,roughness:.65,metalness:.08}));
      blk.position.set(0,0,sz/2);blk.castShadow=true;blk.receiveShadow=true;g.add(blk);
      obstacleGroup.add(g);
    }
    for(const bp of obs.banana_peels||[]){
      const r=bp.radius||.18;
      const g=new THREE.Group();g.position.set(bp.x,bp.y,.008);
      const slick=new THREE.Mesh(new THREE.CircleGeometry(r,24),new THREE.MeshBasicMaterial({color:0xf7d83b,side:THREE.DoubleSide,transparent:true,opacity:.72}));
      g.add(slick);
      const peel=new THREE.Mesh(new THREE.TorusGeometry(r*.45,.022,8,16,Math.PI*1.3),new THREE.MeshStandardMaterial({color:0xffe44d,emissive:0x554400,roughness:.3}));
      peel.position.set(0,0,.015);g.add(peel);
      obstacleGroup.add(g);
    }
    for(const rl of obs.rollers||[]){
      const r=rl.radius||.055,len=rl.length||.84;
      const g=new THREE.Group();g.position.set(rl.x,rl.y,rl.z!=null?rl.z:r);
      const mesh=new THREE.Mesh(new THREE.CylinderGeometry(r,r,len,20),new THREE.MeshStandardMaterial({color:0x8fb3c9,roughness:.35,metalness:.55}));
      mesh.castShadow=true;g.add(mesh);
      const stripe=new THREE.Mesh(new THREE.CylinderGeometry(r*1.02,r*1.02,len*.18,20),new THREE.MeshStandardMaterial({color:0xe86b42,roughness:.4}));
      g.add(stripe);
      obstacleGroup.add(g);dynamicRollers.push(g);
    }
    for(const rk of obs.rocks||[]){
      const sx=rk.size_x||.36,sy=rk.size_y||.34,sz=rk.size_z||.10,zt=rk.z_top!=null?rk.z_top:sz;
      const geom=rk.ellipsoid?new THREE.DodecahedronGeometry(.5,1):new THREE.BoxGeometry(sx,sy,sz);
      if(rk.ellipsoid)geom.scale(sx,sy,sz);
      const mat=new THREE.MeshStandardMaterial({color:0x58626b,roughness:.92,metalness:.05,flatShading:true});
      const mesh=new THREE.Mesh(geom,mat);
      mesh.position.set(rk.x,rk.y,zt-sz*.5);
      mesh.rotation.order='ZYX';mesh.rotation.set(rk.roll||0,rk.pitch||0,rk.yaw||0);
      mesh.castShadow=true;mesh.receiveShadow=true;obstacleGroup.add(mesh);
    }
    for(const lr of obs.loose_rocks||[]){
      const sx=lr.size_x||.24,sy=lr.size_y||.20,sz=lr.size_z||.08;
      const g=new THREE.Group();g.position.set(lr.x,lr.y,lr.z!=null?lr.z:sz*.5);g.rotation.z=lr.yaw||0;
      const geom=lr.ellipsoid?new THREE.DodecahedronGeometry(.5,0):new THREE.BoxGeometry(sx,sy,sz);
      if(lr.ellipsoid)geom.scale(sx,sy,sz);
      const mesh=new THREE.Mesh(geom,new THREE.MeshStandardMaterial({color:0xb58d63,roughness:.85,metalness:.08,flatShading:true}));
      mesh.castShadow=true;mesh.receiveShadow=true;g.add(mesh);
      obstacleGroup.add(g);dynamicLooseRocks.push(g);
    }
    for(const lm of obs.landmines||[]){
      const r=lm.radius||.15,lz=lm.z!=null?Number(lm.z):0;
      const g=new THREE.Group();g.position.set(lm.x,lm.y,lz);
      if(Array.isArray(lm.wall_normal)&&lm.wall_normal.length>=3){
        const nrm=new THREE.Vector3(Number(lm.wall_normal[0]),Number(lm.wall_normal[1]),Number(lm.wall_normal[2])).normalize();
        g.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),nrm);
      }
      const body=new THREE.Mesh(new THREE.CylinderGeometry(r,r*1.05,.024,20),new THREE.MeshStandardMaterial({color:0x2b3036,roughness:.6,metalness:.4}));
      body.rotation.x=Math.PI/2;body.position.set(0,0,.012);g.add(body);
      const cap=new THREE.Mesh(new THREE.CylinderGeometry(r*.42,r*.45,.012,16),new THREE.MeshStandardMaterial({color:0xe83b2e,emissive:0x771108,roughness:.35}));
      cap.rotation.x=Math.PI/2;cap.position.set(0,0,.026);g.add(cap);
      const flashMat=new THREE.MeshBasicMaterial({color:0xff6b2b,side:THREE.DoubleSide,transparent:true,opacity:.9});
      const flash=new THREE.Mesh(new THREE.SphereGeometry(r*1.8,14,10),flashMat);
      flash.position.set(0,0,.08);flash.visible=false;g.add(flash);
      mineFlashes.push({mesh:flash,mat:flashMat,t0:lm.triggered_time!=null?Number(lm.triggered_time):null});
      obstacleGroup.add(g);
    }
    for(const pt of obs.pits||[]){
      const sx=pt.size_x||2.2,sy=pt.size_y||2.2,zTop=pt.z_top!=null?Number(pt.z_top):0;
      const g=new THREE.Group();g.position.set(pt.x,pt.y,zTop);g.rotation.z=pt.yaw||0;
      const depth=7.8;
      if(pt.shape==='well'||Math.abs(sx-sy)<.7){
        // "300" Well of Sparta: deep carved-stone circular abyssal shaft with open top and weathered coping blocks
        const r=Math.max(.65,Math.min(sx,sy)*.48);
        const shaftMat=new THREE.MeshStandardMaterial({color:0x2b2926,roughness:.95,metalness:.05,side:THREE.BackSide});
        const shaft=new THREE.Mesh(new THREE.CylinderGeometry(r,r*.90,depth,32,4,true),shaftMat);
        shaft.rotation.x=Math.PI/2;shaft.position.set(0,0,-depth*.5);g.add(shaft);
        const ringMat=new THREE.MeshStandardMaterial({color:0x4a443b,roughness:.88,side:THREE.DoubleSide});
        for(let d=0.9;d<depth-1.2;d+=1.15){
          const rr=r*(1-.08*(d/depth));
          const ledge=new THREE.Mesh(new THREE.TorusGeometry(rr*.98,.035,6,32),ringMat);
          ledge.position.set(0,0,-d);g.add(ledge);
        }
        const stoneMat=new THREE.MeshStandardMaterial({color:0x7c7262,roughness:.86,metalness:.05});
        const coping=new THREE.Mesh(new THREE.TorusGeometry(r+.11,.13,10,32),stoneMat);
        coping.scale.set(1,1,.45);coping.position.set(0,0,.04);g.add(coping);
        for(let bi=0;bi<16;bi++){
          const ang=(bi/16)*Math.PI*2;
          const blk=new THREE.Mesh(new THREE.BoxGeometry(.28,.16,.11),stoneMat);
          blk.position.set(Math.cos(ang)*(r+.13),Math.sin(ang)*(r+.13),.045);
          blk.rotation.z=ang+Math.PI/2;g.add(blk);
        }
        const abyss=new THREE.Mesh(new THREE.CircleGeometry(r*.92,28),new THREE.MeshBasicMaterial({color:0x050209,side:THREE.DoubleSide}));
        abyss.position.set(0,0,-depth+.05);g.add(abyss);
        const glow=new THREE.Mesh(new THREE.RingGeometry(r*.25,r*.88,28),new THREE.MeshBasicMaterial({color:0x36113a,side:THREE.DoubleSide,transparent:true,opacity:.65}));
        glow.position.set(0,0,-depth+.14);g.add(glow);
      }else{
        const wallMat=new THREE.MeshStandardMaterial({color:0x222933,roughness:.92,side:THREE.DoubleSide});
        for(const [wx,wy,wsx,wsy] of [[0,sy/2,sx,.06],[0,-sy/2,sx,.06],[sx/2,0,.06,sy],[-sx/2,0,.06,sy]]){
          const w=new THREE.Mesh(new THREE.BoxGeometry(wsx,wsy,depth),wallMat);
          w.position.set(wx,wy,-depth*.5);g.add(w);
        }
        const abyss=new THREE.Mesh(new THREE.PlaneGeometry(sx*.98,sy*.98),new THREE.MeshBasicMaterial({color:0x040308,side:THREE.DoubleSide}));
        abyss.position.set(0,0,-depth+.05);g.add(abyss);
        const glow=new THREE.Mesh(new THREE.PlaneGeometry(sx*.86,sy*.86),new THREE.MeshBasicMaterial({color:0x2d0e38,side:THREE.DoubleSide,transparent:true,opacity:.68}));
        glow.position.set(0,0,-depth+.16);g.add(glow);
        const rimMat=new THREE.MeshStandardMaterial({color:0xf5b731,emissive:0x4a3106,roughness:.55});
        const bThick=.08;
        for(const [bx,by,bsx,bsy] of [[0,sy/2+bThick/2,sx+2*bThick,bThick],[0,-sy/2-bThick/2,sx+2*bThick,bThick],[sx/2+bThick/2,0,bThick,sy],[-sx/2-bThick/2,0,bThick,sy]]){
          const bar=new THREE.Mesh(new THREE.BoxGeometry(bsx,bsy,.04),rimMat);
          bar.position.set(bx,by,.01);g.add(bar);
        }
      }
      obstacleGroup.add(g);
    }
    for(const sl of obs.sarlaccs||[]){
      const rOuter=sl.radius||1.25,rMaw=sl.maw_radius||.50,zTop=sl.z_top!=null?Number(sl.z_top):0;
      const g=new THREE.Group();g.position.set(sl.x,sl.y,zTop);
      const sand=new THREE.Mesh(new THREE.RingGeometry(rMaw*.85,rOuter*1.12,32),new THREE.MeshStandardMaterial({color:0xb88b52,roughness:.95,side:THREE.DoubleSide}));
      sand.position.set(0,0,.012);g.add(sand);
      const maw=new THREE.Mesh(new THREE.CircleGeometry(rMaw*.95,28),new THREE.MeshBasicMaterial({color:0x2b120e,side:THREE.DoubleSide}));
      maw.position.set(0,0,.016);g.add(maw);
      const beak=new THREE.Mesh(new THREE.ConeGeometry(rMaw*.28,.22,12),new THREE.MeshStandardMaterial({color:0x522119,roughness:.6}));
      beak.rotation.x=Math.PI/2;beak.position.set(0,0,.09);g.add(beak);
      const toothMat=new THREE.MeshStandardMaterial({color:0xe8dcc2,roughness:.55});
      const teeth=[];
      for(let ti=0;ti<16;ti++){
        const ang=(ti/16)*Math.PI*2;
        const tooth=new THREE.Mesh(new THREE.ConeGeometry(.045,.19,6),toothMat);
        tooth.position.set(Math.cos(ang)*rMaw*.92,Math.sin(ang)*rMaw*.92,.055);
        tooth.rotation.order='ZYX';tooth.rotation.z=ang+Math.PI/2;tooth.rotation.x=-.68;g.add(tooth);
        teeth.push({mesh:tooth,ang});
      }
      const sandBurstMat=new THREE.MeshBasicMaterial({color:0xd9a86c,side:THREE.DoubleSide,transparent:true,opacity:0});
      const sandBurst=new THREE.Mesh(new THREE.RingGeometry(rMaw*.45,rMaw*1.18,28),sandBurstMat);
      sandBurst.position.set(0,0,.045);sandBurst.visible=false;g.add(sandBurst);
      const tentMat=new THREE.MeshStandardMaterial({color:0x9c3e30,roughness:.48,metalness:.08});
      const tipMat=new THREE.MeshStandardMaterial({color:0xc45342,roughness:.42,metalness:.06});
      const idleTents=[];
      // 6 sinuous 3-segment waving tentacles with ZYX Euler order so they splay radially around the maw
      for(let ti=0;ti<6;ti++){
        const ang=(ti/6)*Math.PI*2+.25;
        const seg1=new THREE.Group();seg1.rotation.order='ZYX';
        seg1.position.set(Math.cos(ang)*rMaw*.58,Math.sin(ang)*rMaw*.58,.04);
        const m1=new THREE.Mesh(new THREE.CylinderGeometry(.032,.048,.42,8),tentMat);
        m1.rotation.x=Math.PI/2;m1.position.set(0,0,.21);seg1.add(m1);
        const seg2=new THREE.Group();seg2.position.set(0,0,.40);
        const m2=new THREE.Mesh(new THREE.CylinderGeometry(.021,.032,.36,8),tentMat);
        m2.rotation.x=Math.PI/2;m2.position.set(0,0,.18);seg2.add(m2);
        const seg3=new THREE.Group();seg3.position.set(0,0,.34);
        const m3=new THREE.Mesh(new THREE.CylinderGeometry(.008,.021,.30,8),tipMat);
        m3.rotation.x=Math.PI/2;m3.position.set(0,0,.15);seg3.add(m3);
        seg2.add(seg3);seg1.add(seg2);g.add(seg1);
        idleTents.push({seg1,seg2,seg3,baseAng:ang,phase:ti*1.05,freq:2.4+.32*(ti%3)});
      }
      // 5-segment curved writhing grab tentacle
      const grabSegs=[];
      const grabMat=new THREE.MeshStandardMaterial({color:0xd14332,emissive:0x4a0e08,roughness:.42});
      for(let gi=0;gi<5;gi++){
        const rTop=.042-.006*(gi+1),rBot=.042-.006*gi;
        const seg=new THREE.Mesh(new THREE.CylinderGeometry(rTop,rBot,1.0,10),grabMat);
        seg.visible=false;obstacleGroup.add(seg);grabSegs.push(seg);
      }
      obstacleGroup.add(g);
      sarlaccVisuals.push({x:sl.x,y:sl.y,z:zTop,rMaw,beak,teeth,sandBurst,sandBurstMat,idleTents,grabSegs,events:sl.grab_events||[],swallowEvent:sl.swallow_event||null});
    }
    for(const sp of obs.surface_patches||[]){
      const sx=sp.size_x||2.6,sy=sp.size_y||2.6,kind=sp.kind||'thick_ice',zt=sp.z_top!=null?Number(sp.z_top):0;
      const g=new THREE.Group();g.position.set(sp.x,sp.y,zt);g.rotation.z=sp.yaw||0;
      if(kind==='thick_ice'||kind==='thin_ice'){
        const sheetMat=new THREE.MeshStandardMaterial({color:kind==='thick_ice'?0x9be2ff:0xbbeeff,roughness:.08,metalness:.25,transparent:true,opacity:kind==='thick_ice'?.82:.68});
        const sheet=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,.022),sheetMat);sheet.position.z=.006;g.add(sheet);
        const water=new THREE.Mesh(new THREE.PlaneGeometry(sx*.92,sy*.92),new THREE.MeshStandardMaterial({color:0x0a2b44,roughness:.18,metalness:.35}));
        water.position.z=-.015;water.visible=false;g.add(water);
        surfaceVisuals.push({kind,sheet,water,brokenTime:sp.broken_time!=null?Number(sp.broken_time):null});
      }else if(kind==='sand'||kind==='quicksand'){
        const pad=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,.024),new THREE.MeshStandardMaterial({color:kind==='sand'?0xd8b26e:0xa87c3b,roughness:.96}));
        pad.position.z=.005;g.add(pad);
        let swirl=null;
        if(kind==='quicksand'){
          swirl=new THREE.Mesh(new THREE.RingGeometry(sx*.12,sx*.42,24),new THREE.MeshBasicMaterial({color:0x6d4a1e,side:THREE.DoubleSide,transparent:true,opacity:.65}));
          swirl.position.z=.021;g.add(swirl);
        }
        surfaceVisuals.push({kind,swirl});
      }
      obstacleGroup.add(g);
    }
  }
  const transform=new THREE.Object3D(),a=new THREE.Vector3(),b=new THREE.Vector3(),direction=new THREE.Vector3(),zAxis=new THREE.Vector3(0,0,1);
  const _basisX=new THREE.Vector3(),_basisY=new THREE.Vector3(),_basisZ=new THREE.Vector3(),_basisM=new THREE.Matrix4();
  const _bodyPos=new THREE.Vector3(),_bodyQuat=new THREE.Quaternion(),_localOff=new THREE.Vector3(),_hitPos=new THREE.Vector3(),_tmpForce=new THREE.Vector3();
  let selected=0,arrays=null,frame=0,time=0,playing=false,cameraMode='chase',dirty=true,lastRender=0,lastTick=performance.now(),loadingGeneration=0;
  let oldTarget=new THREE.Vector3(),pathBounds=null,chaseFwd=new THREE.Vector3(1,0,0),savedOrbitOffset=null;
  const _grabPts=[new THREE.Vector3(),new THREE.Vector3(),new THREE.Vector3(),new THREE.Vector3(),new THREE.Vector3(),new THREE.Vector3()];
  const _yAxis=new THREE.Vector3(0,1,0);
  const cache=new Map();
  const run=()=>data.runs[selected];
  const pulses=()=>{const c=run().metrics.disturbances?.config;return c?.pushes||(c?.push?[c.push]:run().metrics.perturbation?.force_y_newtons?[run().metrics.perturbation]:[])};
  const target=()=>{const p=bodies[run().pelvis].position;return new THREE.Vector3(p.x,p.y,Math.min(1.15,Math.max(.35,p.z+.15)))};
  const markDirty=()=>{if(cameraMode==='orbit'){savedOrbitOffset=camera.position.clone().sub(controls.target)}dirty=true};controls.addEventListener('change',markDirty);
  function computeCourseHeading(frameIdx){
    if(!arrays)return new THREE.Vector3(1,0,0);
    const nFrames=run().times.length,pel=run().pelvis,nb=bodies.length;
    const k0=(frameIdx*nb+pel)*7,x0=arrays.bodies[k0],y0=arrays.bodies[k0+1];
    // Look ahead along recorded path (~1.6 s) so upcoming turns/obstacles frame cleanly ahead
    for(const look of [80,140,40,220]){
      const f1=Math.min(nFrames-1,frameIdx+look);
      if(f1>frameIdx){
        const k1=(f1*nb+pel)*7,dx=arrays.bodies[k1]-x0,dy=arrays.bodies[k1+1]-y0,d=Math.hypot(dx,dy);
        if(d>0.45)return new THREE.Vector3(dx/d,dy/d,0);
      }
    }
    // Fallback to pelvis facing direction (local +X projected to XY)
    const q=bodies[pel].quaternion;
    const fx=1-2*(q.y*q.y+q.z*q.z),fy=2*(q.x*q.y+q.w*q.z),fn=Math.hypot(fx,fy);
    return fn>1e-3?new THREE.Vector3(fx/fn,fy/fn,0):new THREE.Vector3(1,0,0);
  }
  function updateWallCutaway(){
    if(!wallMeshes.length)return;
    const cx=camera.position.x,cy=camera.position.y,tx=controls.target.x,ty=controls.target.y;
    const dx=tx-cx,dy=ty-cy,len2=dx*dx+dy*dy;
    for(const wm of wallMeshes){
      let fade=false;
      if(len2>0.25){
        const t=THREE.MathUtils.clamp(((wm.x-cx)*dx+(wm.y-cy)*dy)/len2,0.05,0.92);
        const px=cx+t*dx-wm.x,py=cy+t*dy-wm.y;
        const cw=Math.cos(wm.yaw),sw=Math.sin(wm.yaw);
        const lu=cw*px+sw*py,lv=-sw*px+cw*py;
        if(Math.abs(lu)<=wm.hx+0.45&&Math.abs(lv)<=wm.hy+0.55)fade=true;
      }
      const op=fade?0.20:1.0;
      for(const mt of wm.mats){if(mt.opacity!==op)mt.opacity=op}
    }
  }
  let lastSupportMap=null;
  function updateSupportMap(){
    if(!arrays||!$('#support-details').open)return;
    lastSupportMap=drawSupportMap($('#support-map'),run().telemetry[frame]);
    const s=lastSupportMap;
    $('#support-values').textContent=!s.available?'Measurements unavailable.':
      `COM-centred world axes. ${s.contactAvailable?'Loaded foot-contact hull; CoP includes all floor contacts. Contact sample age '+s.contactAgeMs.toFixed(1)+' ms.':'No solved contact sample at this frame.'} `+
      (s.momentumError?`Momentum error X/Y: ${s.momentumError.map(v=>v.toFixed(2)).join(' / ')} kg·m/s. `:'')+
      (s.braking?'Diamond: pendulum braking approximation, not a reachable foot-landing target.':'Braking approximation unavailable.');
  }

  function pause(){playing=false;$('#play').textContent='▶ Play';dirty=true}
  function updateAtmosphere(){
    // Long runs require a distant camera. Keep the complete path in front of
    // the fog, including when the user zooms out in orbit mode.
    const radius=cameraMode==='wide'?pathBounds.getSize(new THREE.Vector3()).length()/2:2;
    const distance=camera.position.distanceTo(controls.target);
    scene.fog.near=Math.max(18,distance+radius+3);
    scene.fog.far=Math.max(65,scene.fog.near+40);
    const far=Math.max(250,distance+radius+50);
    if(camera.far!==far){camera.far=far;camera.updateProjectionMatrix()}
  }
  function updateCamera(reset=false){
    const current=target();
    if(cameraMode==='wide'){
      if(reset){
        const centre=pathBounds.getCenter(new THREE.Vector3()),radius=pathBounds.getSize(new THREE.Vector3()).length()/2;
        const angle=Math.min(THREE.MathUtils.degToRad(camera.fov/2),Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov/2))*camera.aspect));
        const distance=Math.max(4,radius/Math.sin(angle)*1.12);
        camera.position.copy(centre).add(new THREE.Vector3(.15,-1,.52).normalize().multiplyScalar(distance));controls.target.copy(centre);camera.lookAt(centre);
      }
    }else if(cameraMode==='chase'){
      // Slightly behind and angled off-center relative to course heading, looking ahead down the course!
      const desFwd=computeCourseHeading(frame);
      if(reset)chaseFwd.copy(desFwd);
      else chaseFwd.lerp(desFwd,0.08).normalize();
      const right=new THREE.Vector3(chaseFwd.y,-chaseFwd.x,0);
      const camPos=current.clone().addScaledVector(chaseFwd,-3.35).addScaledVector(right,1.65).add(new THREE.Vector3(0,0,1.55));
      const lookAtPt=current.clone().addScaledVector(chaseFwd,1.95).add(new THREE.Vector3(0,0,-0.08));
      camera.position.copy(camPos);controls.target.copy(lookAtPt);camera.lookAt(lookAtPt);
    }else if(reset){
      if(savedOrbitOffset){
        camera.position.copy(current).add(savedOrbitOffset);controls.target.copy(current);controls.update();
      }else{
        const desFwd=computeCourseHeading(frame);
        const right=new THREE.Vector3(desFwd.y,-desFwd.x,0);
        camera.position.copy(current).addScaledVector(desFwd,-3.35).addScaledVector(right,1.65).add(new THREE.Vector3(0,0,1.55));
        controls.target.copy(current);controls.update();
      }
    }else if($('#follow').checked){
      const delta=current.clone().sub(oldTarget);camera.position.add(delta);controls.target.add(delta);controls.update();
    }
    oldTarget.copy(current);updateWallCutaway();updateAtmosphere();dirty=true;
  }
  function setCamera(mode,preservePose=false){
    cameraMode=mode;controls.enabled=mode==='orbit';$('#follow').disabled=mode!=='orbit';
    for(const button of document.querySelectorAll('[data-camera]'))button.setAttribute('aria-pressed',String(button.dataset.camera===mode));
    $('#camera-hud').textContent={wide:'Fixed camera · full recorded path',chase:'Close chase · drag or scroll to switch to orbit',orbit:'Drag to orbit · wheel to zoom · right-drag to pan'}[mode];
    if(preservePose&&mode==='orbit'){
      $('#follow').checked=true;controls.target.copy(target());controls.update();savedOrbitOffset=camera.position.clone().sub(controls.target);oldTarget.copy(target());updateWallCutaway();updateAtmosphere();dirty=true;
    }else{
      if(mode==='orbit'&&!preservePose)savedOrbitOffset=null;
      updateCamera(true);
    }
  }
  canvas.addEventListener('pointerdown',event=>{
    if(cameraMode==='chase'&&(event.button===0||event.button===2)){setCamera('orbit',true)}
  },{capture:true});
  canvas.addEventListener('wheel',()=>{
    if(cameraMode==='chase'){setCamera('orbit',true)}
  },{capture:true,passive:true});
  function updateMuscles(){
    const start=arrays.muscle_offsets[frame],end=arrays.muscle_offsets[frame+1];
    cylinders.count=end-start;caps.count=2*(end-start);
    for(let i=start,j=0;i<end;i++,j++){
      const k=i*7;a.fromArray(arrays.muscles,k);b.fromArray(arrays.muscles,k+3);const radius=arrays.muscles[k+6];
      direction.copy(b).sub(a);const length=direction.length();
      transform.position.copy(a).add(b).multiplyScalar(.5);transform.quaternion.setFromUnitVectors(zAxis,length>1e-12?direction.divideScalar(length):zAxis);
      transform.scale.set(radius,radius,length/2);transform.updateMatrix();cylinders.setMatrixAt(j,transform.matrix);
      transform.quaternion.identity();transform.scale.setScalar(radius);
      transform.position.copy(a);transform.updateMatrix();caps.setMatrixAt(j*2,transform.matrix);
      transform.position.copy(b);transform.updateMatrix();caps.setMatrixAt(j*2+1,transform.matrix);
    }
    cylinders.instanceMatrix.needsUpdate=true;caps.instanceMatrix.needsUpdate=true;
  }
  function drawChart(){
    if(!arrays)return;
    updateSupportMap();
    const canvas=$('#chart'),width=Math.max(100,canvas.clientWidth),height=78,dpr=Math.min(devicePixelRatio,2);
    if(canvas.width!==Math.round(width*dpr)||canvas.height!==height*dpr){canvas.width=Math.round(width*dpr);canvas.height=height*dpr}
    const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,width,height);
    const allRows=run().telemetry,duration=run().times.at(-1),mode=$('#chart-mode').value;
    const span=$('#chart-window').value==='near'?Math.min(3,duration):duration;
    const start=Math.max(0,Math.min(time-span/2,duration-span)),end=start+span;
    const rows=allRows.filter(r=>r.time>=start-1e-8&&r.time<=end+1e-8);
    const definitions={
      pose:{series:[{name:'Joint error',color:'#7be1ca',value:r=>r.pose_mae}],unit:'rad',minimumMax:.075,threshold:.06,note:'Dashed: original 0.06 tracking limit'},
      load:{series:['r','l'].map((side,i)=>({name:i?'Left':'Right',color:i?'#f2bf78':'#7be1ca',value:r=>r.balance.feet[side].normal_force_newtons??NaN})),unit:'N',minimumMax:100,note:'Right: mint · Left: gold · sampled solver loads'},
      velocity:{series:[{name:'Forward X',color:'#7be1ca',value:r=>r.balance.com_velocity_world[0]},{name:'Sideways Y',color:'#f2bf78',value:r=>r.balance.com_velocity_world[1]}],unit:'m/s',minimumMax:1.2,note:'Forward X: mint · Sideways Y: gold · world axes'},
      tilt:{series:[{name:'Trunk tilt',color:'#7be1ca',value:r=>THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(r.balance.upright_cosine,-1,1)))}],unit:'°',minimumMax:15,note:'Pelvis-to-chest axis, angle from vertical'},
      momentum:{series:['X','Y'].map((axis,i)=>({name:`Momentum error ${axis}`,color:i?'#f2bf78':'#7be1ca',value:r=>r.aligned_balance.targets.horizontal_momentum_error_kg_m_s[i]})),unit:'kg·m/s',minimumMax:10,note:'Actual minus desired horizontal momentum · aligned state'},
      angular:{series:['X','Y','Z'].map((axis,i)=>({name:`Net L${axis}`,color:['#7be1ca','#f2bf78','#8cc7f5'][i],value:r=>r.aligned_balance.whole_body_angular_momentum[i]})),unit:'kg·m²/s',minimumMax:5,note:'Whole-body angular momentum about COM · world axes'},
    };
    for(const [axis,i] of [['x',0],['y',1],['z',2]])definitions[`regions-${axis}`]={
      series:[{name:'Whole body',color:'#7be1ca',value:r=>r.aligned_balance.whole_body_angular_momentum[i]},
        {name:'Arms',color:'#f2bf78',value:r=>r.aligned_balance.angular_by_region_kg_m2_s['right-arm'][i]+r.aligned_balance.angular_by_region_kg_m2_s['left-arm'][i]},
        {name:'Trunk',color:'#f0958b',value:r=>r.aligned_balance.angular_by_region_kg_m2_s['trunk-head-pelvis'][i]},
        {name:'Legs',color:'#8cc7f5',value:r=>r.aligned_balance.angular_by_region_kg_m2_s['right-leg'][i]+r.aligned_balance.angular_by_region_kg_m2_s['left-leg'][i]}],
      unit:'kg·m²/s',minimumMax:5,note:`Signed L${axis.toUpperCase()} about whole-body COM · arms + trunk/head/pelvis + legs = whole body`,
    };
    const chart=definitions[mode],values=chart.series.flatMap(s=>rows.map(s.value)).filter(Number.isFinite);
    const min=Math.min(0,...values),max=Math.max(chart.minimumMax,...values)*1.05;
    const x=t=>35+(width-42)*(t-start)/span,y=v=>height-13-(height-25)*(v-min)/(max-min);
    $('#chart-note').textContent=chart.note+(mode==='load'&&run().metrics.physics_backend==='mujoco_warp-float32'?' · GPU forces sampled 2 ms before state; no initial sample':'');
    const forceEnd=Math.min(end,run().metrics.disturbances?.pushes_cancelled_at_seconds??duration);
    for(const p of pulses().filter(p=>p.start_seconds<forceEnd&&p.start_seconds+p.duration_seconds>start)){const from=Math.max(start,p.start_seconds);c.fillStyle='#f2bf7824';c.fillRect(x(from),0,Math.max(2,x(Math.min(forceEnd,p.start_seconds+p.duration_seconds))-x(from)),height)}
    c.strokeStyle='#526776';c.beginPath();c.moveTo(35,y(0));c.lineTo(width,y(0));c.stroke();
    if(chart.threshold!==undefined){c.strokeStyle='#b59463';c.setLineDash([4,4]);c.beginPath();c.moveTo(35,y(chart.threshold));c.lineTo(width,y(chart.threshold));c.stroke();c.setLineDash([])}
    for(const series of chart.series){c.strokeStyle=series.color;c.lineWidth=1.4;c.beginPath();let connected=false;for(const r of rows){const value=series.value(r);if(!Number.isFinite(value)){connected=false;continue}connected?c.lineTo(x(r.time),y(value)):c.moveTo(x(r.time),y(value));connected=true}c.stroke()}
    c.strokeStyle='#e6edf1';c.lineWidth=1;c.beginPath();c.moveTo(x(time),0);c.lineTo(x(time),height);c.stroke();
    c.fillStyle='#9eb2c0';c.font='10px system-ui';c.fillText(max.toFixed(mode==='pose'?3:1),0,10);c.fillText(chart.unit,0,24);c.fillText(min.toFixed(1),0,height-13);c.fillText(start.toFixed(2)+' s',35,height-1);c.fillText(end.toFixed(2)+' s',width-48,height-1);
    $('#chart-values').textContent=chart.series.map(s=>{const value=s.value(allRows[frame]);return Number.isFinite(value)?`${s.name}: ${value.toFixed(mode==='pose'?4:mode==='load'?0:2)} ${chart.unit}`:`${s.name}: unavailable`}).join(' · ');
    canvas.dataset.start=start;canvas.dataset.end=end;
  }
  function seek(index,resetCamera=false){
    if(!arrays)return;
    frame=Math.max(0,Math.min(run().times.length-1,Math.round(index)));time=run().times[frame];
    for(let i=0;i<bodies.length;i++){
      const k=(frame*bodies.length+i)*7;bodies[i].position.fromArray(arrays.bodies,k);
      bodies[i].quaternion.set(arrays.bodies[k+4],arrays.bodies[k+5],arrays.bodies[k+6],arrays.bodies[k+3]).normalize();
    }
    updateMuscles();
    if(arrays.references){
      let offset=0;
      for(let i=1;i<bodies.length;i++){
        const parent=data.geometry.parents[i];
        if(parent===0)continue;
        for(const body of [parent,i]){const k=(frame*bodies.length+body)*3;referenceVertices.set(arrays.references.subarray(k,k+3),offset);offset+=3}
      }
      referenceGeometry.setDrawRange(0,offset/3);referenceGeometry.attributes.position.needsUpdate=true;reference.visible=$('#reference').checked;
    }else{
      reference.visible=false;
    }
    const showFlyHead=$('#fly-head').checked;
    if(flyHeadGroup)flyHeadGroup.visible=showFlyHead;
    for(const sk of skullMeshes)sk.visible=!showFlyHead;
    cylinders.visible=caps.visible=$('#muscles').checked;trail.visible=$('#trail').checked;
    const useSwatter=$('#fly-swatter').checked;
    swatter.root.visible=false;swatter.burst.visible=false;
    const p=run().metrics.perturbation;let pushed=!!p?.force_y_newtons&&time>=p.start_seconds-1e-8&&time<p.start_seconds+p.duration_seconds-1e-8;
    forceArrow.visible=!useSwatter&&pushed&&$('#forces').checked;forceArrow.position.copy(bodies[run().pelvis].position);forceArrow.setDirection(new THREE.Vector3(0,Math.sign(p?.force_y_newtons||1),0));forceArrow.setLength(.9,.17,.09);
    windArrow.visible=false;
    let forceLabel=`Sideways push · ${p?.force_y_newtons} N`;
    if(arrays.forces){
      for(const [channel,arrow] of [[0,windArrow],[1,forceArrow]]){
        const k=frame*6+channel*3,force=new THREE.Vector3().fromArray(arrays.forces,k),magnitude=force.length();
        arrow.visible=magnitude>.05&&$('#forces').checked&&(channel===0||!useSwatter);
        if(magnitude>.05){const unit=force.divideScalar(magnitude),length=Math.min(1.1,.25+magnitude*.008);arrow.setDirection(unit);arrow.setLength(length,.12,.06);arrow.position.fromArray(arrays.points,k).addScaledVector(unit,-length)}
        if(channel===1){
          pushed=magnitude>.05;
          const list=pulses(),index=list.findIndex(p=>time>=p.start_seconds-1e-8&&time<p.start_seconds+p.duration_seconds-1e-8);
          if(index>=0){
            forceLabel=`Push ${index+1}/${list.length} · ${(list[index]?.location||'pelvis').replaceAll('_',' ')} · ${magnitude.toFixed(magnitude<10?1:0)} N`;
          }else{
            const hitMine=mineFlashes.some(mf=>mf.t0!=null&&time>=mf.t0-0.02&&time<=mf.t0+0.25);
            const hitSwallow=sarlaccVisuals.some(sv=>sv.swallowEvent&&time>=Number(sv.swallowEvent.start_time)-0.02&&time<=Number(sv.swallowEvent.end_time)+0.05);
            const hitSar=sarlaccVisuals.some(sv=>(sv.events||[]).some(e=>time>=Number(e.start_time)-0.02&&time<=Number(e.end_time)+0.02));
            forceLabel=hitSwallow?'Sarlacc DEVOURING Fly-Man!':hitMine?`Landmine blast · ${magnitude.toFixed(0)} N`:hitSar?`Sarlacc tentacle pull · ${magnitude.toFixed(0)} N`:`External force · ${magnitude.toFixed(magnitude<10?1:0)} N`;
          }
        }
      }
      if(useSwatter&&$('#forces').checked){
        const cancelAt=run().metrics.disturbances?.pushes_cancelled_at_seconds;
        const preLead=.16,postTail=.24,dt=run().metrics.control_dt||.02;
        const activePulse=pulses().find(q=>(cancelAt==null||q.start_seconds<cancelAt-1e-8)&&time>=q.start_seconds-preLead&&time<=q.start_seconds+q.duration_seconds+postTail);
        if(activePulse){
          const pEnd=activePulse.start_seconds+activePulse.duration_seconds;
          const impFrame=Math.min(run().times.length-1,Math.max(0,Math.round(activePulse.start_seconds/dt)));
          const fCurK=frame*6+3,fImpK=impFrame*6+3;
          _tmpForce.fromArray(arrays.forces,fCurK);
          let mag=_tmpForce.length();
          if(mag<=.05){
            _tmpForce.fromArray(arrays.forces,fImpK);mag=_tmpForce.length();
            if(mag<=.05&&Array.isArray(activePulse.force_world_newtons||activePulse.force_newtons)){_tmpForce.fromArray(activePulse.force_world_newtons||activePulse.force_newtons);mag=_tmpForce.length()}
          }
          if(mag>.05){
            _basisZ.copy(_tmpForce).divideScalar(mag);
            const upRef=Math.abs(_basisZ.z)<.92?zAxis:new THREE.Vector3(1,0,0);
            _basisX.crossVectors(upRef,_basisZ).normalize();
            _basisY.crossVectors(_basisZ,_basisX).normalize();
            _basisM.makeBasis(_basisX,_basisY,_basisZ);
            swatter.root.quaternion.setFromRotationMatrix(_basisM);
            const targetIdx=data.geometry.body_names.indexOf(activePulse.location||'thoracic1');
            if(new THREE.Vector3().fromArray(arrays.forces,fCurK).length()>.05){
              _hitPos.fromArray(arrays.points,fCurK);
            }else if(targetIdx>=0){
              const ibK=(impFrame*bodies.length+targetIdx)*7;
              _bodyPos.fromArray(arrays.bodies,ibK);
              _bodyQuat.set(arrays.bodies[ibK+4],arrays.bodies[ibK+5],arrays.bodies[ibK+6],arrays.bodies[ibK+3]).normalize();
              _localOff.fromArray(arrays.points,fImpK).sub(_bodyPos).applyQuaternion(_bodyQuat.invert());
              _hitPos.copy(_localOff).applyQuaternion(bodies[targetIdx].quaternion).add(bodies[targetIdx].position);
            }else{_hitPos.fromArray(arrays.points,fImpK)}
            const loc=activePulse.location||'thoracic1';
            const useFlyHead=$('#fly-head').checked;
            const surfRad=loc==='head_neck'?(useFlyHead?.15:.115):loc==='thoracic1'?.145:(loc==='humerus_r'||loc==='humerus_l')?.065:.135;
            _hitPos.addScaledVector(_basisZ,-surfRad);
            swatter.root.position.copy(_hitPos);
            swatter.root.scale.setScalar(THREE.MathUtils.clamp(.76+mag/800,.78,1.08));
            let swing=0,opacity=1;
            if(time<activePulse.start_seconds){
              const u=THREE.MathUtils.clamp((time-(activePulse.start_seconds-preLead))/preLead,0,1);
              swing=-1.15*Math.pow(1-u,2.3);opacity=THREE.MathUtils.clamp(u/.22,0,1);
            }else if(time<=pEnd){
              const u=THREE.MathUtils.clamp((time-activePulse.start_seconds)/Math.max(1e-4,activePulse.duration_seconds),0,1);
              swing=-.05*u;swatter.burst.visible=true;swatter.burst.scale.setScalar(.72+u*.58);
              swatter.dotMat.opacity=1-.35*u;swatter.ringMat.opacity=1-.50*u;swatter.spikeMat.opacity=1-.45*u;
            }else{
              const v=THREE.MathUtils.clamp((time-pEnd)/postTail,0,1);
              swing=-.05-.63*(1-Math.pow(1-v,2));opacity=THREE.MathUtils.clamp((1-v)/.45,0,1);
              if(v<.45){
                const fade=1-v/.45;
                swatter.burst.visible=true;swatter.burst.scale.setScalar(1.30+v*.35);
                swatter.dotMat.opacity=.65*fade;swatter.ringMat.opacity=.50*fade;swatter.spikeMat.opacity=.55*fade;
              }
            }
            swatter.pivot.rotation.x=swing;
            for(const m of swatter.mats){if(m!==swatter.dotMat&&m!==swatter.ringMat&&m!==swatter.spikeMat)m.opacity=opacity}
            swatter.root.visible=true;
          }
        }
      }
    }
    if(dynamicRollers.length&&Array.isArray(run().roller_poses)){
      const rp=run().roller_poses,stride=dynamicRollers.length*7,base=frame*stride;
      for(let k=0;k<dynamicRollers.length;k++){
        const off=base+k*7,g=dynamicRollers[k];
        if(off+6<rp.length){
          const x=rp[off],y=rp[off+1],z=rp[off+2],qw=rp[off+3],qx=rp[off+4],qy=rp[off+5],qz=rp[off+6];
          g.position.set(x,y,z);g.quaternion.set(qx,qy,qz,qw).normalize();g.visible=z>-1.0;
        }
      }
    }
    if(dynamicLooseRocks.length&&Array.isArray(run().loose_poses)){
      const lp=run().loose_poses,stride=dynamicLooseRocks.length*7,base=frame*stride;
      for(let k=0;k<dynamicLooseRocks.length;k++){
        const off=base+k*7,g=dynamicLooseRocks[k];
        if(off+6<lp.length){
          const x=lp[off],y=lp[off+1],z=lp[off+2],qw=lp[off+3],qx=lp[off+4],qy=lp[off+5],qz=lp[off+6];
          g.position.set(x,y,z);g.quaternion.set(qx,qy,qz,qw).normalize();g.visible=z>-1.0;
        }
      }
    }
    for(const mf of mineFlashes){
      if(mf.t0!=null&&time>=mf.t0-1e-8&&time<=mf.t0+.48){
        const u=THREE.MathUtils.clamp((time-mf.t0)/.48,0,1);
        mf.mesh.visible=true;mf.mesh.scale.setScalar(1.0+4.2*u);mf.mat.opacity=.92*(1-u);
      }else{mf.mesh.visible=false}
    }
    for(const sv of surfaceVisuals){
      if(sv.kind==='thin_ice'){
        const brk=sv.brokenTime!=null&&time>=sv.brokenTime;
        sv.sheet.visible=!brk;sv.water.visible=brk;
      }else if(sv.kind==='quicksand'&&sv.swirl){
        sv.swirl.rotation.z=time*1.2;
      }
    }
    for(const sv of sarlaccVisuals){
      const se=sv.swallowEvent;
      const inSwallow=!!(se&&time>=Number(se.start_time)-1e-8&&time<=Number(se.end_time)+.05);
      if(inSwallow){
        const uSw=THREE.MathUtils.clamp((time-Number(se.start_time))/Math.max(.1,Number(se.end_time)-Number(se.start_time)),0,1);
        const chomp=Math.abs(Math.sin(time*17.0));
        if(sv.beak){sv.beak.scale.set(1+.38*chomp,1+.38*chomp,1+.55*chomp);sv.beak.position.z=.09+.08*chomp}
        for(const th of sv.teeth||[]){th.mesh.rotation.x=-.68-.52*chomp;th.mesh.position.z=.055+.03*chomp}
        if(sv.sandBurst){
          const pBurst=(time*2.2)%1.0;
          sv.sandBurst.visible=true;sv.sandBurst.scale.setScalar(.8+1.8*pBurst);sv.sandBurstMat.opacity=.72*(1-pBurst)*(1-.3*uSw);
        }
        // Wrap all 6 tentacles violently inward over Fly-Man as he is dragged down into the maw!
        for(const it of sv.idleTents){
          const ph=time*it.freq*2.6+it.phase;
          it.seg1.rotation.z=it.baseAng+.22*Math.sin(ph);
          it.seg1.rotation.y=-.18+.22*Math.sin(ph*.9);
          it.seg1.rotation.x=.18*Math.cos(ph*1.2);
          it.seg2.rotation.y=-.58+.28*Math.sin(ph-0.6);
          it.seg2.rotation.x=.22*Math.cos(ph*1.4);
          it.seg3.rotation.y=-.75+.30*Math.sin(ph-1.2);
          it.seg3.rotation.x=.26*Math.sin(ph*1.6);
        }
      }else{
        if(sv.beak){sv.beak.scale.set(1,1,1);sv.beak.position.z=.09}
        for(const th of sv.teeth||[]){th.mesh.rotation.x=-.68;th.mesh.position.z=.055}
        if(sv.sandBurst)sv.sandBurst.visible=false;
        for(const it of sv.idleTents){
          const ph=time*it.freq+it.phase;
          it.seg1.rotation.z=it.baseAng+.42*Math.sin(ph*.72);
          it.seg1.rotation.y=.52+.32*Math.sin(ph);
          it.seg1.rotation.x=.22*Math.cos(ph*1.15);
          it.seg2.rotation.y=.38+.36*Math.sin(ph-0.85);
          it.seg2.rotation.x=.28*Math.cos(ph*1.3-0.7);
          it.seg3.rotation.y=.42+.40*Math.sin(ph-1.7);
          it.seg3.rotation.x=.34*Math.sin(ph*1.5-1.2);
        }
      }
      const ev=inSwallow?se:(sv.events||[]).find(e=>time>=Number(e.start_time)-1e-8&&time<=Number(e.end_time)+1e-8);
      if(ev){
        const bid=ev.body_index!=null&&bodies[ev.body_index]?ev.body_index:run().pelvis;
        a.set(sv.x,sv.y,sv.z+.04);b.copy(bodies[bid].position);
        const nS=sv.grabSegs.length,dx=b.x-a.x,dy=b.y-a.y,lenXY=Math.max(.05,Math.hypot(dx,dy));
        const px=-dy/lenXY,py=dx/lenXY;
        for(let pi=0;pi<=nS;pi++){
          const u=pi/nS,arch=Math.sin(u*Math.PI);
          const writhe=arch*.14*Math.sin(time*8.5-u*5.2);
          _grabPts[pi].set(
            THREE.MathUtils.lerp(a.x,b.x,u)+px*writhe,
            THREE.MathUtils.lerp(a.y,b.y,u)+py*writhe,
            THREE.MathUtils.lerp(a.z,b.z,u)+arch*.26+.05*arch*Math.cos(time*7.0-u*4.0)
          );
        }
        for(let gi=0;gi<nS;gi++){
          const p0=_grabPts[gi],p1=_grabPts[gi+1],seg=sv.grabSegs[gi];
          direction.copy(p1).sub(p0);const dLen=direction.length();
          if(dLen>1e-3){
            seg.visible=true;seg.position.copy(p0).add(p1).multiplyScalar(.5);
            seg.quaternion.setFromUnitVectors(_yAxis,direction.divideScalar(dLen));
            seg.scale.set(1,dLen*1.04,1);
          }else{seg.visible=false}
        }
      }else{
        for(const seg of sv.grabSegs)seg.visible=false;
      }
    }
    const fallEv=(run().metrics.fall_events||[]).find(fe=>time>=fe.fall_time-1e-8&&(fe.recovered_time==null||time<=fe.recovered_time+1.0));
    const fallen=fallEv?(fallEv.recovered_time==null||time<fallEv.recovered_time):!!(run().metrics.physical_fall&&time>=run().metrics.physical_fall.time-1e-8);
    const recoveredNow=!!(fallEv&&fallEv.recovered_time!=null&&time>=fallEv.recovered_time-1e-8);
    $('#event').textContent=recoveredNow?`Recovered from fall · ${fallEv.recovered_time.toFixed(2)} s`:fallen?(fallEv?'Fall · getting back up…':'Physical fall · recording aftermath'):pushed?forceLabel:run().threshold_frame!==null&&frame>=run().threshold_frame?'Pose-tracking limit crossed':windArrow.visible?'Gentle wind':'';
    if(run().metrics.invalid_transition&&time>=run().metrics.invalid_transition.time-1e-8)$('#event').textContent='Simulator stopped · invalid next transition';
    const row=run().telemetry[frame];
    $('#frame-hud').textContent=`Step ${frame} / ${run().times.length-1} · pelvis ${row.height.toFixed(3)} m · pose error ${row.pose_mae.toFixed(4)}`;
    if(/^graph_teacher_(?:(legs|upper|arms)_)?rescue$/.test(run().metrics.controller_type)||run().metrics.controller_type==='graph_teacher_timed_correction'){
      const takeover=run().metrics.correction||run().metrics.rescue,active=takeover?.takeover_time!=null&&time>=takeover.takeover_time-1e-8;
      $('#frame-hud').textContent+=active?` · Teacher: ${takeover.teacher_controlled_muscles||700} muscles`:' · Fly: all muscles';
    }
    $('#time').textContent=`${time.toFixed(2)} / ${run().times.at(-1).toFixed(2)} s`;$('#timeline').value=frame;
    $('#legend').hidden=!reference.visible;updateCamera(resetCamera);drawChart();dirty=true;
  }
  async function selectRun(index){
    const generation=++loadingGeneration;pause();$('#loading').hidden=false;$('#loading').textContent='Loading the recorded run…';
    const next=Number(index);
    const entry=data.runs[next];
    if(!entry.packed||!entry.telemetry){
      $('#loading').textContent=`Loading ${entry.slug||'episode'}…`;
      await loadRunPayload(entry);
      if(generation!==loadingGeneration)return;
    }
    let loaded=cache.get(next);
    if(!loaded){loaded=await unpack(entry.packed);cache.set(next,loaded);if(cache.size>2)cache.delete([...cache.keys()].find(k=>k!==next))}
    if(generation!==loadingGeneration)return;
    selected=next;arrays=loaded;$('#run').value=selected;
    if($('#run-counter'))$('#run-counter').textContent=`${selected+1} / ${data.runs.length}`;
    if($('#prev-run'))$('#prev-run').disabled=selected<=0;
    if($('#next-run'))$('#next-run').disabled=selected>=data.runs.length-1;
    if(entry.slug&&history.replaceState){const u=new URL(location.href);u.searchParams.set('ep',entry.slug);u.searchParams.delete('run');history.replaceState(null,'',u)}
    updateRunGridActive();
    const r=run(),m=r.metrics;
    const hasBalance=r.telemetry.every(row=>row.balance?.feet&&row.balance?.com_velocity_world&&Number.isFinite(row.balance.upright_cosine));
    const hasCentroidal=r.telemetry.every(row=>['aligned-centroidal-v1','gpu-state-cpu-kinematics-v1'].includes(row.aligned_balance?.measurement_version)&&row.aligned_balance.angular_by_region_kg_m2_s&&row.aligned_balance.targets?.horizontal_momentum_error_kg_m_s);
    for(const option of $('#chart-mode').options)option.disabled=['momentum','angular'].includes(option.value)||option.value.startsWith('regions-')?!hasCentroidal:option.value!=='pose'&&!hasBalance;
    if($('#chart-mode').selectedOptions[0]?.disabled)$('#chart-mode').value='pose';
    const intervention=/^(graph|teacher)_(upper|arms)_replay$/.exec(m.controller_type);
    const trainingUnit=m.training_algorithm==='ppo'?'RL steps':m.training_algorithm==='episodic_readout_search'?'search simulation steps':m.training_algorithm==='supervised_planned_stability_readout'?'teaching fit updates':m.training_algorithm==='supervised_impact_readout'?'readout fit updates':m.training_algorithm==='supervised_impact_input'?'force-cued fit updates':m.training_algorithm==='supervised_balance_input'?'balance-input fit updates':!m.training_algorithm||m.training_algorithm==='imitation'?'imitation updates':'controller steps';
    let controllerLabel=m.controller_type==='graph'?`Fly graph · ${(m.student_training_steps/1000).toFixed(0)}k ${trainingUnit}`:m.controller_type==='mlp'?'Conventional MLP':m.mode==='teacher'?'Released teacher':m.controller_type||m.mode||'Controller';
    if(m.controller_type==='graph_noise_probe'){
      const temporal=m.exploration_temporal_rho>0?` · temporal correlation ρ=${m.exploration_temporal_rho}`:'';
      const bounds=m.exploration_command_clip?' · bounded commands':' · unclipped diagnostic';
      controllerLabel=m.raw_coordinate_std!=null
        ?`Fly graph · frozen · 8-coordinate noise σ=${m.raw_coordinate_std}${temporal} · bounded muscle corrections · no learning`
        :`Fly graph · frozen ${(m.student_training_steps/1000).toFixed(0)}k · command noise σ=${m.exploration_std}${temporal}${bounds} · no learning`;
    }
    if(m.controller_type==='graph_planner_teaching')controllerLabel=m.planner_teaching?.branch==='unchanged'?'Frozen fly graph · unchanged search control':'Frozen fly graph + offline searched correction · teaching diagnostic';
    if(intervention)controllerLabel=`${intervention[1]==='graph'?'Fly graph':'Teacher'} · calm ${intervention[2]==='arms'?'shoulder/arm':'torso/arm'} commands replayed`;
    const teacherRescue=/^graph_teacher_(?:(legs|upper|arms)_)?rescue$/.exec(m.controller_type);
    if(teacherRescue)controllerLabel=`Fly graph → teacher ${teacherRescue[1]||'whole-body'} takeover · diagnostic`;
    const timedCorrection=m.controller_type==='graph_teacher_timed_correction',takeover=m.correction||m.rescue;
    if(timedCorrection)controllerLabel='Fly graph → teacher whole-body takeover · training-only timed correction';
    if(m.physics_backend==='mujoco_warp-float32')controllerLabel+=' · Warp GPU physics';
    if(m.external_force_cue_version)controllerLabel+=['graph-stability-readout-v1','graph-coordinate-readout-v1'].includes(m.actor_balance_feature_version)?' · continuous balance correction':m.actor_balance_feature_version==='graph-impact-readout-v1'?' · load-triggered graph output adjustment':' · force-activated balance input';
    const hasRef=Boolean(loaded.references);
    $('#reference').disabled=!hasRef;
    if(!hasRef)$('#reference').checked=false;
    const paceBits=[];
    if(m.pace_tier)paceBits.push(`pace: ${m.pace_tier}`);
    if(m.time_target_s!=null)paceBits.push(`target ${Number(m.time_target_s).toFixed(0)}s`);
    if(m.course_score!=null)paceBits.push(`score ${Number(m.course_score).toFixed(1)}`);
    $('#run-title').textContent=r.label;$('#run-subtitle').textContent=`${controllerLabel} · seed ${m.seed}${paceBits.length?' · '+paceBits.join(' · '):''}`;
    $('#reason').textContent=r.reason;$('#duration').textContent=r.times.at(-1).toFixed(2);$('#distance').textContent=m.pelvis_displacement[0].toFixed(2);
    $('#status').textContent=m.termination_reason==='horizon'?(m.fall_count>0?`Recovered ${m.recovered_falls}/${m.fall_count} fall(s) · 20 s`:'Completed reference horizon'):'Stopped on tracking error';$('#status').classList.toggle('failed',m.termination_reason!=='horizon'||(m.unrecovered_falls||0)>0);
    $('#trace').href='../../'+r.path+'/metrics.json';$('#timeline').max=r.times.length-1;
    $('#footnote').textContent=m.termination_reason==='horizon'?'Completed the configured physical tracking horizon. This is a selected example; it does not establish longer-term stability.':'Recording ends at the first tracking-limit violation. It does not show whether the controller would keep walking, recover or fall afterward.';
    if(m.diagnostic_continuation){
      const unrec=(m.unrecovered_falls!=null)?m.unrecovered_falls:(m.physical_fall?1:0);
      $('#status').textContent=unrec>0?'Unrecovered physical fall':(m.fall_count>0?`Recovered ${m.recovered_falls}/${m.fall_count} fall(s)`:'Continuation · no fall detected');
      $('#status').classList.toggle('failed',unrec>0);
      $('#footnote').textContent=`Diagnostic continuation. The original tracking failure ${m.first_tracking_failure_seconds===null?'was not reached':`occurred at ${m.first_tracking_failure_seconds.toFixed(2)} s`}. The controller kept acting; this run is excluded from original benchmark completion rates. ${data.body_variant==='full'?'Articulated torso, arms, and upper-body floor contacts.':'Upper body is rigid.'} Force arrows show direction/location; lengths are illustrative.`;
      if(m.invalid_transition){$('#status').textContent='Simulator stopped · invalid transition';$('#footnote').textContent+=' Only the valid prefix is shown; the simulator reset/invalid transition was discarded.'}
    }
    if(data.tendons_hidden){$('#muscles').checked=false;$('#muscles').disabled=true;$('#footnote').textContent+=' Tendon graphics omitted; recorded muscle control is unchanged.'}
    if(m.recovery&&m.recovery.classification!=='no_push')$('#footnote').textContent+=` Stability diagnostic: ${m.recovery.classification.replaceAll('_',' ')}.`;
    if(['graph-stability-readout-v1','graph-coordinate-readout-v1'].includes(m.actor_balance_feature_version))$('#footnote').textContent+=' Balance correction stays active during unforced walking and after a push ends. The earlier response to measured load is also retained; no future pushes are visible to the controller.';
    else if(m.external_force_cue_version&&m.controller_type!=='graph_planner_teaching')$('#footnote').textContent+=' Recovery uses a decaying trace of actual applied external load. It has no access to future pushes; this is additional load sensing.';
    if(m.controller_type==='graph_planner_teaching')$('#footnote').textContent+=' Offline teaching diagnostic: the search knew this particular force case and evaluated its future outcome. The graph is frozen; any added correction is zero after 3.6 s. This is not a learned recovery controller or evidence of generalization.';
    if(teacherRescue||timedCorrection)$('#footnote').textContent+=takeover?.takeover_time!=null?` Teacher took over ${takeover.teacher_controlled_muscles||700} muscle commands at ${takeover.takeover_time.toFixed(2)} s. This is a mixed-controller diagnostic, not learned fly recovery.`:' No teacher takeover occurred in this diagnostic.';
    const points=[];pathBounds=new THREE.Box3();
    for(let i=0;i<r.times.length;i++){
      const k=(i*bodies.length+r.pelvis)*7;const p=new THREE.Vector3(arrays.bodies[k],arrays.bodies[k+1],.008);points.push(p);pathBounds.expandByPoint(p);
    }
    pathBounds.min.add(new THREE.Vector3(-1,-1,0));pathBounds.max.add(new THREE.Vector3(1,1,2.2));
    trail.geometry.dispose();trail.geometry=new THREE.BufferGeometry().setFromPoints(points);
    populateObstacles(m.obstacles);
    $('#events').replaceChildren();
    const tmBox=$('#timeline-markers');if(tmBox)tmBox.replaceChildren();
    const durMax=Math.max(1e-3,r.times.at(-1));
    function addMarker(tSec,cls){if(!tmBox||!Number.isFinite(tSec))return;const el=document.createElement('span');el.className=`timeline-mark ${cls}`;el.style.left=`${THREE.MathUtils.clamp((tSec/durMax)*100,0,100).toFixed(2)}%`;tmBox.append(el)}
    function eventButton(label,at){const button=document.createElement('button');button.textContent=label;button.onclick=()=>{pause();seek(at)};$('#events').append(button)}
    pulses().forEach((push,index)=>{if(push.start_seconds<r.times.at(-1)&&!(m.disturbances?.pushes_cancelled_at_seconds!=null&&m.disturbances.pushes_cancelled_at_seconds<=push.start_seconds)){addMarker(push.start_seconds,'push');eventButton(`↗ Push ${index+1} · ${push.start_seconds.toFixed(2)}–${(push.start_seconds+push.duration_seconds).toFixed(2)} s`,Math.round(push.start_seconds/m.control_dt))}});
    if(r.threshold_frame!==null)eventButton(`Tracking limit · ${r.times[r.threshold_frame].toFixed(2)} s`,r.threshold_frame);
    if(Array.isArray(m.fall_events)&&m.fall_events.length){
      m.fall_events.forEach((fe,idx)=>{addMarker(fe.fall_time,'fall');eventButton(fe.recovered_time!=null?`Fall ${idx+1} · ${fe.fall_time.toFixed(2)}→${fe.recovered_time.toFixed(2)} s`:`Unrecovered fall · ${fe.fall_time.toFixed(2)} s`,Math.round(fe.fall_time/m.control_dt))});
    }else if(m.physical_fall){addMarker(m.physical_fall.time,'fall');eventButton(`Fall · ${m.physical_fall.time.toFixed(2)} s`,Math.round(m.physical_fall.time/m.control_dt))}
    for(const lm of m.obstacles?.landmines||[]){if(lm.triggered_time!=null){addMarker(lm.triggered_time,'mine');eventButton(`💥 Landmine · ${lm.triggered_time.toFixed(2)} s`,Math.round(lm.triggered_time/m.control_dt))}}
    for(const sl of m.obstacles?.sarlaccs||[]){for(const ge of sl.grab_events||[]){if(ge.start_time!=null){addMarker(Number(ge.start_time),'sarlacc');eventButton(`🐙 Sarlacc grab · ${Number(ge.start_time).toFixed(2)} s`,Math.round(Number(ge.start_time)/m.control_dt))}}}
    if(takeover?.takeover_time!=null)eventButton(`Teacher takeover · ${takeover.takeover_time.toFixed(2)} s`,Math.round(takeover.takeover_time/m.control_dt));
    if(!$('#events').children.length){const text=document.createElement('small');text.textContent=m.disturbances?.config.wind?'Gentle changing wind throughout the run':'No perturbation · completed horizon';$('#events').append(text)}
    $('#loading').hidden=true;seek(0,true);
  }
  function runOutcomeInfo(r){
    const m=r.metrics||{},pf=m.physical_fall,nf=Number(m.falls_count??m.fall_count??0),nr=Number(m.falls_recovered??m.recovered_falls??0),unrec=Number(m.unrecovered_falls??(pf?1:0));
    const dur=r.duration_s!=null?r.duration_s:(Array.isArray(r.times)?r.times.at(-1):null);
    const durStr=dur!=null?`${Number(dur).toFixed(0)}s`:'';
    if(pf||unrec>0)return {kind:'fail',badge:`✗ ${pf?`${pf.time.toFixed(1)}s`:'fall'}`};
    if(nf>0)return {kind:'rec',badge:`↻ ${nr}/${nf} rec · ${durStr}`};
    return {kind:'ok',badge:`✓ 0 falls · ${durStr}`};
  }
  let gridFilter='all',gridQuery='';
  function updateRunGridActive(){
    document.querySelectorAll('#run-grid-body .run-card').forEach(btn=>btn.classList.toggle('active',Number(btn.dataset.idx)===selected));
  }
  function renderRunGrid(){
    const body=$('#run-grid-body');if(!body)return;
    body.replaceChildren();
    const q=gridQuery.trim().toLowerCase();
    const grouped=new Map();
    data.runs.forEach((r,i)=>{
      const info=runOutcomeInfo(r);
      if(gridFilter!=='all'&&info.kind!==gridFilter)return;
      const hay=`${r.slug||''} ${r.label||''} ${r.group||''} ${r.reason||''}`.toLowerCase();
      if(q&&!hay.includes(q))return;
      const gName=r.group||'Runs';
      if(!grouped.has(gName))grouped.set(gName,[]);
      grouped.get(gName).push({r,i,info});
    });
    if(!grouped.size){const p=document.createElement('p');p.className='reason';p.textContent='No recorded runs match this filter.';body.append(p);return}
    for(const [gName,items] of grouped){
      const h=document.createElement('div');h.className='run-group-title';h.textContent=`${gName} (${items.length})`;body.append(h);
      const grid=document.createElement('div');grid.className='run-grid';
      for(const {r,i,info} of items){
        const card=document.createElement('button');card.type='button';card.className='run-card'+(i===selected?' active':'');card.dataset.idx=String(i);
        const top=document.createElement('div');top.className='run-card-top';
        const slugEl=document.createElement('span');slugEl.textContent=`#${i+1} · ${r.slug||`run-${i+1}`}`;
        const badge=document.createElement('span');badge.className=`run-badge ${info.kind}`;badge.textContent=info.badge;
        top.append(slugEl,badge);
        const title=document.createElement('div');title.className='run-card-title';title.textContent=(r.label||'').replace(/\s*\([^)]*\)\s*$/,'');
        const meta=document.createElement('div');meta.className='run-card-meta';
        const dx=r.metrics?.pelvis_displacement?.[0];
        meta.innerHTML=`<span>${dx!=null?`dx ${dx>=0?'+':''}${Number(dx).toFixed(2)} m`:''}</span><span>${r.frame_count||r.times?.length||0} frames</span>`;
        card.append(top,title,meta);
        card.onclick=()=>{closeRunGrid();selectRun(i).catch(showError)};
        grid.append(card);
      }
      body.append(grid);
    }
  }
  function openRunGrid(){const m=$('#run-grid-modal');if(!m)return;renderRunGrid();m.hidden=false;if($('#run-grid-search'))$('#run-grid-search').focus()}
  function closeRunGrid(){const m=$('#run-grid-modal');if(m)m.hidden=true}
  if($('#prev-run'))$('#prev-run').onclick=()=>{if(selected>0)selectRun(selected-1).catch(showError)};
  if($('#next-run'))$('#next-run').onclick=()=>{if(selected<data.runs.length-1)selectRun(selected+1).catch(showError)};
  if($('#open-run-grid'))$('#open-run-grid').onclick=openRunGrid;
  if($('#close-run-grid'))$('#close-run-grid').onclick=closeRunGrid;
  if($('#run-grid-modal'))$('#run-grid-modal').onclick=e=>{if(e.target===$('#run-grid-modal'))closeRunGrid()};
  if($('#run-grid-search'))$('#run-grid-search').oninput=e=>{gridQuery=e.target.value;renderRunGrid()};
  document.querySelectorAll('#run-grid-filters button').forEach(btn=>{
    btn.onclick=()=>{
      gridFilter=btn.dataset.filter;
      document.querySelectorAll('#run-grid-filters button').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
      renderRunGrid();
    };
  });
  const groups=new Map();
  data.runs.forEach((r,i)=>{if(!groups.has(r.group)){const group=document.createElement('optgroup');group.label=r.group;groups.set(r.group,group);$('#run').append(group)}const option=document.createElement('option');option.value=i;option.textContent=r.label;groups.get(r.group).append(option)});
  $('#run').onchange=()=>selectRun($('#run').value).catch(showError);
  $('#chart-mode').onchange=drawChart;
  $('#support-details').ontoggle=updateSupportMap;
  $('#chart-window').onchange=drawChart;
  for(const button of document.querySelectorAll('[data-camera]'))button.onclick=()=>setCamera(button.dataset.camera);
  $('#reset-camera').onclick=()=>updateCamera(true);
  $('#play').onclick=()=>{if(playing)pause();else{if(frame===run().times.length-1)seek(0);playing=true;lastTick=performance.now();$('#play').textContent='Ⅱ Pause'}};
  $('#previous').onclick=()=>{pause();seek(frame-1)};$('#next').onclick=()=>{pause();seek(frame+1)};
  const SPEEDS=[0.1,0.25,0.5,1,2,4];let speedIdx=3;
  function setSpeedIdx(i){
    speedIdx=Math.max(0,Math.min(SPEEDS.length-1,i));
    document.querySelectorAll('#speed-pills button').forEach((btn,idx)=>btn.setAttribute('aria-pressed',String(idx===speedIdx)));
  }
  document.querySelectorAll('#speed-pills button').forEach((btn,idx)=>{btn.onclick=()=>setSpeedIdx(idx)});
  $('#speed-pills').addEventListener('wheel',e=>{e.preventDefault();setSpeedIdx(speedIdx+(e.deltaY<0?1:-1))},{passive:false});
  $('#timeline').oninput=()=>{pause();seek(Number($('#timeline').value))};
  for(const id of ['muscles','reference','trail','forces','fly-head','fly-swatter'])$('#'+id).onchange=()=>seek(frame);
  $('#follow').onchange=()=>{
    const current=target();
    if($('#follow').checked){camera.position.add(current.clone().sub(controls.target));controls.target.copy(current);controls.update()}
    oldTarget.copy(current);dirty=true;
  };
  $('#chart').onclick=event=>{const rect=$('#chart').getBoundingClientRect();pause();seek((event.clientX-rect.left)/rect.width*(run().times.length-1))};
  document.addEventListener('keydown',event=>{
    if(event.ctrlKey||event.metaKey||event.altKey)return;
    const modalOpen=Boolean($('#run-grid-modal')&&!$('#run-grid-modal').hidden);
    if(event.key==='Escape'&&modalOpen){closeRunGrid();return}
    if(modalOpen)return;
    const tag=event.target?.tagName||'';
    const isTextInput=(tag==='TEXTAREA'||tag==='SELECT'||(tag==='INPUT'&&!['range','checkbox','button'].includes(event.target.type)));
    if(isTextInput)return;
    if(event.code==='Space'&&tag!=='BUTTON'){event.preventDefault();$('#play').click()}
    if(event.code==='ArrowRight'&&tag!=='INPUT')$('#next').click();
    if(event.code==='ArrowLeft'&&tag!=='INPUT')$('#previous').click();
    if(event.key==='['&&selected>0)selectRun(selected-1).catch(showError);
    if(event.key===']'&&selected<data.runs.length-1)selectRun(selected+1).catch(showError);
    if(event.key==='+'||event.key==='='||event.code==='NumpadAdd'){event.preventDefault();setSpeedIdx(speedIdx+1)}
    if(event.key==='-'||event.key==='_'||event.code==='NumpadSubtract'){event.preventDefault();setSpeedIdx(speedIdx-1)}
    if(event.key==='g'||event.key==='G'){event.preventDefault();openRunGrid()}
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  function resize(){const stage=$('#stage');renderer.setSize(stage.clientWidth,stage.clientHeight,false);camera.aspect=stage.clientWidth/stage.clientHeight;camera.updateProjectionMatrix();if(arrays){updateCamera(cameraMode==='wide');drawChart()}dirty=true}
  new ResizeObserver(resize).observe($('#stage'));resize();
  const qp=new URLSearchParams(location.search);
  if(['1','true','yes'].includes(qp.get('flyhead')||''))$('#fly-head').checked=true;
  if(['1','true','yes'].includes(qp.get('swatter')||''))$('#fly-swatter').checked=true;
  let initialRun=0;
  const qRun=qp.get('ep')||qp.get('run');
  if(qRun){
    const match=data.runs.findIndex((r,idx)=>String(idx)===qRun||r.slug===qRun||r.path?.split('/').at(-1)===qRun||r.metrics?.case_id===qRun);
    if(match>=0)initialRun=match;
  }
  await selectRun(initialRun);setCamera('chase');
  window.__viewer={ready:true,selectRun,seek,state:()=>({selected,frame,time,playing,speed:SPEEDS[speedIdx],cameraMode,camera:camera.position.toArray(),target:controls.target.toArray(),bodyTarget:target().toArray(),chaseHeading:[chaseFwd.x,chaseFwd.y],reference:reference.visible,pushVisible:forceArrow.visible,windVisible:windArrow.visible,flyHead:!!(flyHeadGroup&&flyHeadGroup.visible),swatterVisible:swatter.root.visible,pushOrigin:forceArrow.position.toArray(),muscleCount:cylinders.count,geometryCount:objects.length,renderer:renderer.getContext().getParameter(renderer.getContext().RENDERER)}),
    supportMap:()=>lastSupportMap,
    visibility(){updateAtmosphere();camera.updateMatrixWorld(true);const p=target(),depth=-p.clone().applyMatrix4(camera.matrixWorldInverse).z;return {ndc:p.project(camera).toArray(),fogFraction:THREE.MathUtils.clamp((depth-scene.fog.near)/(scene.fog.far-scene.fog.near),0,1)}},
    verifyFrame(index){seek(index);scene.updateMatrixWorld(true);const probe=run().probes.find(p=>p.frame===index);if(!probe)throw new Error('No probe for frame');return probe.vertices.map(p=>({expected:p.world,actual:objects[p.geom].localToWorld(new THREE.Vector3().fromArray(p.local)).toArray()}))},
    probes:()=>run().probes.map(p=>p.frame),runs:()=>data.runs.map(r=>({label:r.label,frames:r.times?r.times.length:(r.frame_count||0),threshold:r.threshold_frame})),
    forceSample:()=>arrays.forces?{forces:[...arrays.forces.slice(frame*6,frame*6+6)],points:[...arrays.points.slice(frame*6,frame*6+6)]}:null,
    projectVertex(geom,local){scene.updateMatrixWorld(true);return objects[geom].localToWorld(new THREE.Vector3().fromArray(local)).toArray()}};
  function animate(now){requestAnimationFrame(animate);if(now-lastRender<1000/30)return;const elapsed=Math.min(.25,(now-lastTick)/1000);lastTick=now;
    if(playing&&arrays){const duration=run().times.at(-1);let nextTime=time+elapsed*SPEEDS[speedIdx];if(nextTime>=duration){if($('#loop').checked)nextTime=0;else{nextTime=duration;pause()}}const nextFrame=Math.min(run().times.length-1,Math.floor((nextTime+1e-8)/run().metrics.control_dt));if(nextFrame!==frame)seek(nextFrame);time=nextTime;dirty=true}
    if(dirty){updateAtmosphere();renderer.render(scene,camera);dirty=false;lastRender=now}
  }
  requestAnimationFrame(animate);
}
function showError(error){console.error(error);$('#loading').hidden=false;$('#loading').classList.add('error');$('#loading').textContent=`Viewer could not open: ${error.message}. The recorded videos remain available through the link above.`;window.__viewerError=String(error)}
main().catch(showError);
