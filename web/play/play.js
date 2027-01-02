import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import flyHeadAsset from '../viewer/fly-head-mesh.json';

const $=s=>document.querySelector(s);

async function unpack(packed){
  const decoded=atob(packed.gzip),compressed=new Uint8Array(decoded.length);
  for(let i=0;i<decoded.length;i++)compressed[i]=decoded.charCodeAt(i);
  const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buffer=await new Response(stream).arrayBuffer();
  return Object.fromEntries(Object.entries(packed.fields).map(([key,field])=>[
    key,new (field.type==='u32'?Uint32Array:Float32Array)(buffer,field.offset,field.length)
  ]));
}

async function buildFlyHead(){
  const group=new THREE.Group();
  const unpacked=await unpack(flyHeadAsset.packed);
  const eyeCanvas=document.createElement('canvas');eyeCanvas.width=256;eyeCanvas.height=256;
  const ectx=eyeCanvas.getContext('2d');
  ectx.fillStyle='#4a0604';ectx.fillRect(0,0,256,256);
  for(let row=-1;row<=13;row++){
    for(let col=-1;col<=11;col++){
      const cx=col*24+(row&1?12:0),cy=row*21;
      const g=ectx.createRadialGradient(cx-2.6,cy-2.6,1.2,cx,cy,9.8);
      g.addColorStop(0,'#ff7763');g.addColorStop(.45,'#d41c13');g.addColorStop(1,'#3b0403');
      ectx.fillStyle=g;ectx.beginPath();ectx.arc(cx,cy,9.4,0,Math.PI*2);ectx.fill();
    }
  }
  const eyeTex=new THREE.CanvasTexture(eyeCanvas);
  eyeTex.wrapS=eyeTex.wrapT=THREE.RepeatWrapping;eyeTex.repeat.set(14,14);eyeTex.colorSpace=THREE.SRGBColorSpace;
  const chitinCanvas=document.createElement('canvas');chitinCanvas.width=256;chitinCanvas.height=256;
  const cctx=chitinCanvas.getContext('2d');
  cctx.fillStyle='#c98234';cctx.fillRect(0,0,256,256);
  for(let i=0;i<1800;i++){
    const x=(i*73)%256,y=(i*139)%256,r=1+(i%4);
    cctx.fillStyle=i%3===0?'rgba(255,214,145,0.14)':i%3===1?'rgba(95,48,14,0.16)':'rgba(218,148,68,0.12)';
    cctx.beginPath();cctx.arc(x,y,r,0,Math.PI*2);cctx.fill();
  }
  const chitinTex=new THREE.CanvasTexture(chitinCanvas);
  chitinTex.wrapS=chitinTex.wrapT=THREE.RepeatWrapping;chitinTex.repeat.set(5,5);chitinTex.colorSpace=THREE.SRGBColorSpace;
  const materials={
    eyes:new THREE.MeshStandardMaterial({color:0xffffff,map:eyeTex,bumpMap:eyeTex,bumpScale:.0035,roughness:.2,metalness:.14,emissive:0x300503,emissiveIntensity:.65,side:THREE.DoubleSide}),
    body:new THREE.MeshStandardMaterial({color:0xffe4bd,map:chitinTex,bumpMap:chitinTex,bumpScale:.0018,roughness:.44,metalness:.06,side:THREE.DoubleSide}),
    ocelli:new THREE.MeshStandardMaterial({color:0xc23814,emissive:0x3b0b02,roughness:.16,metalness:.12,side:THREE.DoubleSide}),
    bristles:new THREE.MeshStandardMaterial({color:0x1a110b,roughness:.38,metalness:.08,side:THREE.DoubleSide}),
    labrum:new THREE.MeshStandardMaterial({color:0xd9aa6c,map:chitinTex,roughness:.5,metalness:.04,side:THREE.DoubleSide}),
  };
  for(const bucket of flyHeadAsset.groups){
    const geom=new THREE.BufferGeometry();
    geom.setAttribute('position',new THREE.BufferAttribute(unpacked[bucket.pos],3));
    geom.setAttribute('uv',new THREE.BufferAttribute(unpacked[bucket.uv],2));
    geom.setIndex(new THREE.BufferAttribute(unpacked[bucket.index],1));
    geom.computeVertexNormals();geom.computeBoundingSphere();
    group.add(new THREE.Mesh(geom,materials[bucket.name]||materials.body));
  }
  return group;
}

function buildFlySwatter(){
  const root=new THREE.Group();root.visible=false;
  const pivot=new THREE.Group();pivot.position.set(0,-.78,0);root.add(pivot);
  const redMat=new THREE.MeshStandardMaterial({color:0xe63946,roughness:.35});
  const shaftMat=new THREE.MeshStandardMaterial({color:0xc5d0d8,roughness:.42});
  const gripMat=new THREE.MeshStandardMaterial({color:0x263038,roughness:.78});
  const grip=new THREE.Mesh(new THREE.CylinderGeometry(.015,.018,.24,12),gripMat);grip.position.set(0,.12,-.018);pivot.add(grip);
  const shaft=new THREE.Mesh(new THREE.CylinderGeometry(.007,.010,.44,10),shaftMat);shaft.position.set(0,.44,-.018);pivot.add(shaft);
  const pw=.24,ph=.28,pz=-.015,py=.78,border=.016;
  pivot.add(new THREE.Mesh(new THREE.BoxGeometry(pw,border,.014),redMat)).position.set(0,py+ph/2-border/2,pz);
  const bot=new THREE.Mesh(new THREE.BoxGeometry(pw,border,.014),redMat);bot.position.set(0,py-ph/2+border/2,pz);pivot.add(bot);
  for(const sx of [-1,1]){const s=new THREE.Mesh(new THREE.BoxGeometry(border,ph,.014),redMat);s.position.set(sx*(pw/2-border/2),py,pz);pivot.add(s)}
  for(let i=1;i<=7;i++){const r=new THREE.Mesh(new THREE.BoxGeometry(.005,ph-border,.009),redMat);r.position.set(-pw/2+i*(pw/8),py,pz);pivot.add(r)}
  for(let j=1;j<=8;j++){const r=new THREE.Mesh(new THREE.BoxGeometry(pw-border,.005,.009),redMat);r.position.set(0,py-ph/2+j*(ph/9),pz);pivot.add(r)}
  const burst=new THREE.Mesh(new THREE.TorusGeometry(.13,.018,10,24),new THREE.MeshBasicMaterial({color:0xffd166,transparent:true,opacity:.9}));
  burst.position.z=.006;root.add(burst);
  return {root,pivot,burst};
}

async function main(){
  const canvas=$('#viewport');
  const renderer=new THREE.WebGLRenderer({canvas,antialias:true,powerPreference:'low-power'});
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.35;

  const scene=new THREE.Scene();scene.background=new THREE.Color('#111e28');scene.fog=new THREE.Fog('#111e28',22,78);
  const camera=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,.03,260);camera.up.set(0,0,1);
  const controls=new OrbitControls(camera,canvas);controls.enableDamping=true;controls.dampingFactor=.12;
  controls.minDistance=.9;controls.maxDistance=55;controls.maxPolarAngle=Math.PI*.49;

  scene.add(new THREE.HemisphereLight(0xe4f3ff,0x34414a,2.2));
  const keyLight=new THREE.DirectionalLight(0xffe7c9,3.4);keyLight.position.set(4,-5,8);scene.add(keyLight);
  const fillLight=new THREE.DirectionalLight(0xaed9ed,1.5);fillLight.position.set(-4,4,4);scene.add(fillLight);

  const floor=new THREE.Mesh(new THREE.PlaneGeometry(180,180),new THREE.MeshStandardMaterial({color:0x0d1b25,roughness:1}));
  floor.position.z=-.02;scene.add(floor);
  const grid=new THREE.GridHelper(140,140,0x476472,0x344f5e);grid.rotation.x=Math.PI/2;grid.position.z=.002;scene.add(grid);

  const obstacleGroup=new THREE.Group();scene.add(obstacleGroup);
  const swatter=buildFlySwatter();scene.add(swatter.root);

  let bodies=[],pelvisIdx=1,dynamicRollers=[],dynamicLoose=[],mineFlashes=[],sarlaccVisuals=[],surfaceVisuals=[],wallMeshes=[];
  let oldTarget=new THREE.Vector3(),hasCameraInit=false,simTime=0;
  let lastMinesT=[],lastSarlaccs=[],lastSurfaces=[],lastSwat=null;
  const _grabPts=[0,1,2,3,4,5].map(()=>new THREE.Vector3());
  const _yAxis=new THREE.Vector3(0,1,0),_zAxis=new THREE.Vector3(0,0,1);
  const _dir=new THREE.Vector3(),_bX=new THREE.Vector3(),_bY=new THREE.Vector3(),_bZ=new THREE.Vector3(),_bM=new THREE.Matrix4();

  // Build 24-bit LED HUD
  const axisNames=['U_fwd','U_lat','U_turn','U_hgt'];
  const bitsGrid=$('#bits-grid');
  const ledEls=[];
  for(let ax=0;ax<4;ax++){
    const lbl=document.createElement('span');lbl.className='axis-lbl';lbl.textContent=axisNames[ax];bitsGrid.appendChild(lbl);
    const wrap=document.createElement('div');wrap.className='leds';
    for(let b=0;b<6;b++){const d=document.createElement('div');d.className='led';wrap.appendChild(d);ledEls.push(d)}
    bitsGrid.appendChild(wrap);
  }

  async function initSkeleton(geo){
    for(const b of bodies)scene.remove(b);
    bodies=geo.body_names.map(()=>{const g=new THREE.Group();scene.add(g);return g});
    const unpacked=await unpack(geo.packed);
    const meshMap=new Map();
    for(const [id,fields] of Object.entries(geo.meshes)){
      const g=new THREE.BufferGeometry();
      g.setAttribute('position',new THREE.BufferAttribute(unpacked[fields.position],3));
      g.setIndex(new THREE.BufferAttribute(unpacked[fields.index],1));
      g.computeVertexNormals();g.computeBoundingSphere();meshMap.set(Number(id),g);
    }
    const matCache=new Map();
    const headIdx=geo.body_names.indexOf('head_neck');
    for(const d of geo.geoms){
      if(d.body===headIdx&&(d.name==='skull'||d.name==='jaw'))continue;
      const g=d.type==='mesh'?meshMap.get(d.mesh):new THREE.CapsuleGeometry(d.size[0],d.size[1]*2,4,8).rotateX(Math.PI/2);
      const k=d.rgba.join(',');
      if(!matCache.has(k))matCache.set(k,new THREE.MeshStandardMaterial({color:new THREE.Color().setRGB(...d.rgba.slice(0,3)),roughness:.68,opacity:d.rgba[3],transparent:d.rgba[3]<1}));
      const m=new THREE.Mesh(g,matCache.get(k));m.position.fromArray(d.position);
      const q=d.quaternion_wxyz;m.quaternion.set(q[1],q[2],q[3],q[0]);bodies[d.body].add(m);
    }
    if(headIdx>=0)bodies[headIdx].add(await buildFlyHead());
  }

  function populateObstacles(obs){
    obstacleGroup.clear();dynamicRollers=[];dynamicLoose=[];mineFlashes=[];sarlaccVisuals=[];surfaceVisuals=[];wallMeshes=[];
    floor.position.z=-.02;grid.visible=true;
    if(!obs)return;
    if(Array.isArray(obs.pits)&&obs.pits.length>0){floor.position.z=-8.4;grid.visible=false}
    for(const wp of obs.waypoints||[]){
      const ring=new THREE.Mesh(new THREE.RingGeometry(.45,.62,28),new THREE.MeshBasicMaterial({color:0x4ce4cb,side:THREE.DoubleSide,transparent:true,opacity:.75}));
      ring.position.set(wp.x,wp.y,.016);obstacleGroup.add(ring);
      const orb=new THREE.Mesh(new THREE.SphereGeometry(.11,12,10),new THREE.MeshStandardMaterial({color:0x7ff5df,emissive:0x278a78}));
      orb.position.set(wp.x,wp.y,1.65);obstacleGroup.add(orb);
    }
    for(const p of obs.pillars||[]){
      const r=p.radius||.42,h=p.height||2.0;
      const m=new THREE.Mesh(new THREE.CylinderGeometry(r,r,h,24),new THREE.MeshStandardMaterial({color:0xe0583c,roughness:.45}));
      m.rotation.x=Math.PI/2;m.position.set(p.x,p.y,h/2);obstacleGroup.add(m);
    }
    for(const wl of obs.walls||[]){
      const sx=wl.size_x||3,sy=wl.size_y||.26,sz=wl.size_z||1.8;
      const g=new THREE.Group();g.position.set(wl.x,wl.y,0);g.rotation.z=wl.yaw||0;
      const mat=new THREE.MeshStandardMaterial({color:0x4b5c6b,roughness:.72,transparent:true,opacity:1});
      const b=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),mat);b.position.z=sz/2;g.add(b);
      obstacleGroup.add(g);wallMeshes.push({mat,x:wl.x,y:wl.y,yaw:wl.yaw||0,hx:sx*.5,hy:sy*.5});
    }
    for(const rp of obs.ramps||[]){
      const sx=rp.size_x||1.44,sy=rp.size_y||3.30,sz=rp.size_z||.40,pt=rp.pitch||0,rl=rp.roll||0,zt=rp.z_top!=null?rp.z_top:.1;
      const m=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),new THREE.MeshStandardMaterial({color:0x557b64,roughness:.84}));
      m.position.set(rp.x,rp.y,zt-(sz*.5)/Math.max(.5,Math.cos(pt)*Math.cos(rl)));
      m.rotation.order='ZYX';m.rotation.set(rl,pt,rp.yaw||0);obstacleGroup.add(m);
    }
    for(const b of obs.low_bars||[]){
      const g=new THREE.Group();g.position.set(b.x,b.y,0);g.rotation.z=b.yaw||0;
      const bz=b.bar_bottom_z||1.56,w=b.width_y||2.4,dx=b.depth_x||.22;
      const bar=new THREE.Mesh(new THREE.BoxGeometry(dx,w+.14,.12),new THREE.MeshStandardMaterial({color:0xf2b738,roughness:.35}));
      bar.position.z=bz+.06;g.add(bar);
      if(b.lower_bar_top_z>0){
        const lb=new THREE.Mesh(new THREE.BoxGeometry(dx,w+.14,b.lower_bar_top_z),new THREE.MeshStandardMaterial({color:0xf27c38,roughness:.35}));
        lb.position.z=b.lower_bar_top_z/2;g.add(lb);
      }
      obstacleGroup.add(g);
    }
    for(const st of obs.steps||[]){
      const sx=st.size_x||1.1,sy=st.size_y||2.8,sz=st.size_z||.08,zt=st.z_top!=null?st.z_top:sz;
      const g=new THREE.Group();g.position.set(st.x,st.y,0);g.rotation.z=st.yaw||0;
      const slab=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),new THREE.MeshStandardMaterial({color:0x385161,roughness:.7}));
      slab.position.z=zt-sz/2;g.add(slab);
      const edge=new THREE.Mesh(new THREE.BoxGeometry(sx+.01,sy+.01,.014),new THREE.MeshStandardMaterial({color:0x6de3cb,emissive:0x17473e}));
      edge.position.z=zt-.004;g.add(edge);obstacleGroup.add(g);
    }
    for(const db of obs.debris||[]){
      const m=new THREE.Mesh(new THREE.BoxGeometry(db.size_x||.22,db.size_y||1.2,db.size_z||.09),new THREE.MeshStandardMaterial({color:0xc97b36,roughness:.65}));
      m.position.set(db.x,db.y,(db.size_z||.09)/2);m.rotation.z=db.yaw||0;obstacleGroup.add(m);
    }
    for(const bp of obs.banana_peels||[]){
      const m=new THREE.Mesh(new THREE.CircleGeometry(bp.radius||.18,20),new THREE.MeshBasicMaterial({color:0xf7d83b,side:THREE.DoubleSide,transparent:true,opacity:.75}));
      m.position.set(bp.x,bp.y,.01);obstacleGroup.add(m);
    }
    for(const rl of obs.rollers||[]){
      const g=new THREE.Group();g.position.set(rl.x,rl.y,rl.radius||.055);
      g.add(new THREE.Mesh(new THREE.CylinderGeometry(rl.radius||.055,rl.radius||.055,rl.length||.84,18),new THREE.MeshStandardMaterial({color:0x8fb3c9,metalness:.5,roughness:.35})));
      obstacleGroup.add(g);dynamicRollers.push(g);
    }
    for(const rk of obs.rocks||[]){
      const sx=rk.size_x||.36,sy=rk.size_y||.34,sz=rk.size_z||.10,zt=rk.z_top!=null?rk.z_top:sz;
      const m=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,sz),new THREE.MeshStandardMaterial({color:0x58626b,roughness:.92,flatShading:true}));
      m.position.set(rk.x,rk.y,zt-sz*.5);m.rotation.order='ZYX';m.rotation.set(rk.roll||0,rk.pitch||0,rk.yaw||0);obstacleGroup.add(m);
    }
    for(const lr of obs.loose_rocks||[]){
      const g=new THREE.Group();g.position.set(lr.x,lr.y,.05);
      g.add(new THREE.Mesh(new THREE.BoxGeometry(.22,.20,.08),new THREE.MeshStandardMaterial({color:0xb58d63,roughness:.85})));
      obstacleGroup.add(g);dynamicLoose.push(g);
    }
    for(const lm of obs.landmines||[]){
      const r=lm.radius||.15,lz=lm.z!=null?Number(lm.z):0;
      const g=new THREE.Group();g.position.set(lm.x,lm.y,lz);
      if(Array.isArray(lm.wall_normal)&&lm.wall_normal.length>=3){
        const n=new THREE.Vector3(lm.wall_normal[0],lm.wall_normal[1],lm.wall_normal[2]).normalize();
        g.quaternion.setFromUnitVectors(_zAxis,n);
      }
      const body=new THREE.Mesh(new THREE.CylinderGeometry(r,r*1.05,.024,18),new THREE.MeshStandardMaterial({color:0x2b3036,metalness:.4}));
      body.rotation.x=Math.PI/2;body.position.z=.012;g.add(body);
      const cap=new THREE.Mesh(new THREE.CylinderGeometry(r*.42,r*.45,.012,14),new THREE.MeshStandardMaterial({color:0xe83b2e,emissive:0x771108}));
      cap.rotation.x=Math.PI/2;cap.position.z=.026;g.add(cap);
      const fMat=new THREE.MeshBasicMaterial({color:0xff6b2b,transparent:true,opacity:.9});
      const flash=new THREE.Mesh(new THREE.SphereGeometry(r*1.9,12,10),fMat);flash.position.z=.08;flash.visible=false;g.add(flash);
      mineFlashes.push({mesh:flash,mat:fMat});obstacleGroup.add(g);
    }
    for(const pt of obs.pits||[]){
      const r=Math.max(.65,Math.min(pt.size_x||2.2,pt.size_y||2.2)*.48),depth=7.8;
      const g=new THREE.Group();g.position.set(pt.x,pt.y,0);
      const shaft=new THREE.Mesh(new THREE.CylinderGeometry(r,r*.9,depth,28,4,true),new THREE.MeshStandardMaterial({color:0x2b2926,roughness:.95,side:THREE.BackSide}));
      shaft.rotation.x=Math.PI/2;shaft.position.z=-depth*.5;g.add(shaft);
      const coping=new THREE.Mesh(new THREE.TorusGeometry(r+.11,.13,10,28),new THREE.MeshStandardMaterial({color:0x7c7262,roughness:.86}));
      coping.scale.set(1,1,.45);coping.position.z=.04;g.add(coping);
      const abyss=new THREE.Mesh(new THREE.CircleGeometry(r*.92,24),new THREE.MeshBasicMaterial({color:0x050209,side:THREE.DoubleSide}));
      abyss.position.z=-depth+.05;g.add(abyss);obstacleGroup.add(g);
    }
    for(const sl of obs.sarlaccs||[]){
      const rO=sl.radius||1.3,rM=sl.maw_radius||.50;
      const g=new THREE.Group();g.position.set(sl.x,sl.y,0);
      const sand=new THREE.Mesh(new THREE.RingGeometry(rM*.85,rO*1.12,28),new THREE.MeshStandardMaterial({color:0xb88b52,roughness:.95,side:THREE.DoubleSide}));
      sand.position.z=.012;g.add(sand);
      const maw=new THREE.Mesh(new THREE.CircleGeometry(rM*.95,24),new THREE.MeshBasicMaterial({color:0x2b120e,side:THREE.DoubleSide}));
      maw.position.z=.016;g.add(maw);
      const beak=new THREE.Mesh(new THREE.ConeGeometry(rM*.28,.22,12),new THREE.MeshStandardMaterial({color:0x522119,roughness:.6}));
      beak.rotation.x=Math.PI/2;beak.position.z=.09;g.add(beak);
      const teeth=[],tMat=new THREE.MeshStandardMaterial({color:0xe8dcc2,roughness:.55});
      for(let ti=0;ti<16;ti++){
        const ang=(ti/16)*Math.PI*2;
        const th=new THREE.Mesh(new THREE.ConeGeometry(.045,.19,6),tMat);
        th.position.set(Math.cos(ang)*rM*.92,Math.sin(ang)*rM*.92,.055);
        th.rotation.order='ZYX';th.rotation.z=ang+Math.PI/2;th.rotation.x=-.68;g.add(th);teeth.push(th);
      }
      const tentMat=new THREE.MeshStandardMaterial({color:0x9c3e30,roughness:.48});
      const tipMat=new THREE.MeshStandardMaterial({color:0xc45342,roughness:.42});
      const idleTents=[];
      for(let ti=0;ti<6;ti++){
        const ang=(ti/6)*Math.PI*2+.25;
        const seg1=new THREE.Group();seg1.rotation.order='ZYX';seg1.position.set(Math.cos(ang)*rM*.58,Math.sin(ang)*rM*.58,.04);
        const m1=new THREE.Mesh(new THREE.CylinderGeometry(.032,.048,.42,8),tentMat);m1.rotation.x=Math.PI/2;m1.position.z=.21;seg1.add(m1);
        const seg2=new THREE.Group();seg2.position.z=.40;
        const m2=new THREE.Mesh(new THREE.CylinderGeometry(.021,.032,.36,8),tentMat);m2.rotation.x=Math.PI/2;m2.position.z=.18;seg2.add(m2);
        const seg3=new THREE.Group();seg3.position.z=.34;
        const m3=new THREE.Mesh(new THREE.CylinderGeometry(.008,.021,.30,8),tipMat);m3.rotation.x=Math.PI/2;m3.position.z=.15;seg3.add(m3);
        seg2.add(seg3);seg1.add(seg2);g.add(seg1);
        idleTents.push({seg1,seg2,seg3,baseAng:ang,phase:ti*1.05,freq:2.4+.32*(ti%3)});
      }
      const grabSegs=[],gMat=new THREE.MeshStandardMaterial({color:0xd14332,emissive:0x4a0e08,roughness:.42});
      for(let gi=0;gi<5;gi++){const s=new THREE.Mesh(new THREE.CylinderGeometry(.042-.006*(gi+1),.042-.006*gi,1,8),gMat);s.visible=false;obstacleGroup.add(s);grabSegs.push(s)}
      obstacleGroup.add(g);sarlaccVisuals.push({x:sl.x,y:sl.y,beak,teeth,idleTents,grabSegs});
    }
    for(const sp of obs.surface_patches||[]){
      const sx=sp.size_x||2.6,sy=sp.size_y||2.6,kind=sp.kind||'thick_ice';
      const g=new THREE.Group();g.position.set(sp.x,sp.y,sp.z_top||0);g.rotation.z=sp.yaw||0;
      if(kind==='thick_ice'||kind==='thin_ice'){
        const col=kind==='thick_ice'?0x9be2ff:0xbbeeff;
        const sheetMat=new THREE.MeshStandardMaterial({color:col,roughness:.08,metalness:.25,transparent:true,opacity:kind==='thick_ice'?.82:.68});
        const sheet=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,.022),sheetMat);sheet.position.z=.006;g.add(sheet);
        const water=new THREE.Mesh(new THREE.PlaneGeometry(sx*.92,sy*.92),new THREE.MeshStandardMaterial({color:0x0a2b44,roughness:.18,metalness:.35}));
        water.position.z=-.015;water.visible=false;g.add(water);
        const crackMat=new THREE.MeshBasicMaterial({color:0x1b4b6b,transparent:true,opacity:0});
        const crack=new THREE.Mesh(new THREE.RingGeometry(sx*.08,sx*.38,7),crackMat);crack.position.z=.02;g.add(crack);
        surfaceVisuals.push({kind,sheet,sheetMat,water,crack,crackMat});
      }else if(kind==='sand'||kind==='quicksand'){
        const col=kind==='sand'?0xd8b26e:0xa87c3b;
        const sandMat=new THREE.MeshStandardMaterial({color:col,roughness:.96,metalness:0});
        const pad=new THREE.Mesh(new THREE.BoxGeometry(sx,sy,.024),sandMat);pad.position.z=.005;g.add(pad);
        let swirl=null;
        if(kind==='quicksand'){
          swirl=new THREE.Mesh(new THREE.RingGeometry(sx*.12,sx*.42,24),new THREE.MeshBasicMaterial({color:0x6d4a1e,side:THREE.DoubleSide,transparent:true,opacity:.65}));
          swirl.position.z=.021;g.add(swirl);
        }
        surfaceVisuals.push({kind,pad,swirl});
      }
      obstacleGroup.add(g);
    }
  }

  // WebSocket live connection
  const wsPort=new URLSearchParams(location.search).get('ws')||'8767';
  const wsUrl=`ws://${location.hostname||'localhost'}:${wsPort}`;
  let ws=null,keys={};

  function send(obj){if(ws&&ws.readyState===1)ws.send(JSON.stringify(obj))}
  function triggerSwat(heavy=false){
    if(!bodies[pelvisIdx])return;
    const p=bodies[pelvisIdx].position;
    const dir=p.clone().sub(camera.position);dir.z=0;
    if(dir.lengthSq()<1e-4)dir.set(-1,0,0);else dir.normalize();
    send({type:'swat',fx:dir.x,fy:dir.y,fz:0,body:heavy?'thoracic1':'head_neck',heavy});
  }

  function applyArenaMsg(a){
    pelvisIdx=a.pelvis||1;
    const sel=$('#arena-select');
    if(sel.options.length===0&&a.arenas){
      for(const it of a.arenas){const o=document.createElement('option');o.value=it.id;o.textContent=it.label;sel.appendChild(o)}
    }
    sel.value=a.arena_id;
    setModeUI(a.control_mode);
    populateObstacles(a.obstacles);
    hasCameraInit=false;
    $('#death-banner').style.display='none';
  }
  function setModeUI(m){
    $('#mode-human').classList.toggle('active',m==='human');
    $('#mode-vision').classList.toggle('active',m==='vision');
  }

  function connect(){
    ws=new WebSocket(wsUrl);ws.binaryType='arraybuffer';
    ws.onopen=()=>{$('#conn-dot').classList.remove('off')};
    ws.onclose=()=>{$('#conn-dot').classList.add('off');setTimeout(connect,1200)};
    ws.onmessage=async ev=>{
      if(typeof ev.data==='string'){
        const m=JSON.parse(ev.data);
        if(m.type==='init'){await initSkeleton(m.geometry);applyArenaMsg(m.arena)}
        else if(m.type==='arena'){applyArenaMsg(m)}
        else if(m.type==='mode'){setModeUI(m.control_mode)}
        else if(m.type==='hud'){
          simTime=m.time;
          $('#st-time').textContent=`${m.time.toFixed(2)}s`;
          $('#st-spd').textContent=`${m.speed.toFixed(2)} m/s`;
          $('#st-z').textContent=`${m.pelvis_z.toFixed(2)} m`;
          $('#st-ms').textContent=`${m.tick_ms.toFixed(1)} ms`;
          $('#st-cmd').textContent=`cmd [${m.cmd4.join(', ')}]`+(m.active_surface?` · ${m.active_surface.toUpperCase()}`:'');
          setModeUI(m.control_mode);
          for(let i=0;i<24;i++)ledEls[i].classList.toggle('on',Boolean(m.u_bits[i]));
          lastMinesT=m.mines_t||[];lastSarlaccs=m.sarlaccs||[];lastSurfaces=m.surfaces||[];lastSwat=m.swat||null;
          if(m.dead){
            $('#death-msg').textContent=m.dead_reason||'Simulation ended.';
            $('#death-banner').style.display='block';
          }
        }
        return;
      }
      const dv=new DataView(ev.data);
      if(dv.getUint32(0,true)!==0x464C5931)return;
      const nB=dv.getUint16(8,true),nR=dv.getUint16(10,true),nL=dv.getUint16(12,true);
      const fl=new Float32Array(ev.data,16);
      let off=0;
      for(let i=0;i<nB&&i<bodies.length;i++,off+=7){
        bodies[i].position.set(fl[off],fl[off+1],fl[off+2]);
        bodies[i].quaternion.set(fl[off+4],fl[off+5],fl[off+6],fl[off+3]).normalize();
      }
      for(let i=0;i<nR&&i<dynamicRollers.length;i++,off+=7){
        dynamicRollers[i].position.set(fl[off],fl[off+1],fl[off+2]);
        dynamicRollers[i].quaternion.set(fl[off+4],fl[off+5],fl[off+6],fl[off+3]).normalize();
      }
      for(let i=0;i<nL&&i<dynamicLoose.length;i++,off+=7){
        dynamicLoose[i].position.set(fl[off],fl[off+1],fl[off+2]);
        dynamicLoose[i].quaternion.set(fl[off+4],fl[off+5],fl[off+6],fl[off+3]).normalize();
      }
      if(bodies[pelvisIdx]){
        const p=bodies[pelvisIdx].position;
        const curT=new THREE.Vector3(p.x,p.y,Math.min(1.2,Math.max(.35,p.z+.15)));
        if(!hasCameraInit){
          camera.position.copy(curT).add(new THREE.Vector3(-3.4,-1.65,1.6));
          controls.target.copy(curT);oldTarget.copy(curT);hasCameraInit=true;
        }else{
          const delta=curT.clone().sub(oldTarget);
          camera.position.add(delta);controls.target.add(delta);oldTarget.copy(curT);
        }
      }
    };
  }
  connect();

  // Keyboard & button controls
  window.addEventListener('keydown',e=>{
    if(e.target.tagName==='SELECT')return;
    if(['Space','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Tab'].includes(e.code))e.preventDefault();
    if(e.code==='Space'&&!e.repeat){send({type:'dive_roll'});return}
    if(e.code==='KeyR'&&!e.repeat){send({type:'reset'});return}
    if(e.code==='KeyF'&&!e.repeat){triggerSwat(e.shiftKey);return}
    if(e.code==='KeyG'&&!e.repeat){triggerSwat(true);return}
    if(e.code==='Tab'&&!e.repeat){
      const nextMode=$('#mode-vision').classList.contains('active')?'human':'vision';
      send({type:'mode',mode:nextMode});return;
    }
    if(e.code.startsWith('Digit')&&!e.repeat){
      const idx=Number(e.code.slice(5))-1,sel=$('#arena-select');
      if(idx>=0&&idx<sel.options.length){sel.selectedIndex=idx;send({type:'arena',arena_id:sel.value});return}
    }
    keys[e.code]=true;send({type:'keys',keys});
  });
  window.addEventListener('keyup',e=>{keys[e.code]=false;send({type:'keys',keys})});
  $('#arena-select').addEventListener('change',e=>{e.target.blur();send({type:'arena',arena_id:e.target.value})});
  $('#mode-human').addEventListener('click',e=>{e.target.blur();send({type:'mode',mode:'human'})});
  $('#mode-vision').addEventListener('click',e=>{e.target.blur();send({type:'mode',mode:'vision'})});
  $('#btn-swat').addEventListener('click',e=>{e.target.blur();triggerSwat(false)});
  $('#btn-heavy').addEventListener('click',e=>{e.target.blur();triggerSwat(true)});
  $('#btn-reset').addEventListener('click',e=>{e.target.blur();send({type:'reset'})});
  $('#death-respawn').addEventListener('click',e=>{e.target.blur();send({type:'reset'})});

  window.addEventListener('resize',()=>{
    camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);
  });
  renderer.setSize(innerWidth,innerHeight);

  function animate(){
    requestAnimationFrame(animate);
    controls.update();
    // Mine flashes
    for(let i=0;i<mineFlashes.length;i++){
      const t0=lastMinesT[i];
      if(t0!=null&&simTime>=t0&&simTime<=t0+.48){
        const u=(simTime-t0)/.48;
        mineFlashes[i].mesh.visible=true;mineFlashes[i].mesh.scale.setScalar(1+4.2*u);mineFlashes[i].mat.opacity=.92*(1-u);
      }else{mineFlashes[i].mesh.visible=false}
    }
    // Live Surface Patches (cracking/shattering thin ice & swirling quicksand!)
    for(let i=0;i<surfaceVisuals.length;i++){
      const sv=surfaceVisuals[i],hs=lastSurfaces[i]||{};
      if(sv.kind==='thin_ice'){
        const broken=hs.broken_time!=null;
        sv.sheet.visible=!broken;
        sv.water.visible=broken;
        sv.crackMat.opacity=broken?0:Math.min(.9,(hs.stress||0)*1.35);
      }else if(sv.kind==='quicksand'&&sv.swirl){
        sv.swirl.rotation.z=simTime*(.9+(hs.sink_depth||0)*2.5);
      }
    }
    // Sarlacc live sinuous tentacles + chomping swallow
    for(let i=0;i<sarlaccVisuals.length;i++){
      const sv=sarlaccVisuals[i],hs=lastSarlaccs[i]||{};
      const sw=hs.swallow,gr=hs.grab;
      const inSw=!!(sw&&simTime>=sw.start_time);
      if(inSw){
        const ch=Math.abs(Math.sin(simTime*17));
        sv.beak.scale.set(1+.38*ch,1+.38*ch,1+.55*ch);
        for(const th of sv.teeth)th.rotation.x=-.68-.52*ch;
        for(const it of sv.idleTents){
          const ph=simTime*it.freq*2.6+it.phase;
          it.seg1.rotation.set(.18*Math.cos(ph*1.2),-.18+.22*Math.sin(ph*.9),it.baseAng+.22*Math.sin(ph));
          it.seg2.rotation.set(.22*Math.cos(ph*1.4),-.58+.28*Math.sin(ph-.6),0);
          it.seg3.rotation.set(.26*Math.sin(ph*1.6),-.75+.30*Math.sin(ph-1.2),0);
        }
      }else{
        sv.beak.scale.set(1,1,1);
        for(const th of sv.teeth)th.rotation.x=-.68;
        for(const it of sv.idleTents){
          const ph=simTime*it.freq+it.phase;
          it.seg1.rotation.set(.22*Math.cos(ph*1.15),.52+.32*Math.sin(ph),it.baseAng+.42*Math.sin(ph*.72));
          it.seg2.rotation.set(.28*Math.cos(ph*1.3-.7),.38+.36*Math.sin(ph-.85),0);
          it.seg3.rotation.set(.34*Math.sin(ph*1.5-1.2),.42+.40*Math.sin(ph-1.7),0);
        }
      }
      const ev=inSw?sw:(gr&&simTime<=gr.end_time+.06?gr:null);
      if(ev&&bodies[pelvisIdx]){
        const bid=ev.body_index!=null&&bodies[ev.body_index]?ev.body_index:pelvisIdx;
        const aV=new THREE.Vector3(sv.x,sv.y,.04),bV=bodies[bid].position;
        const dx=bV.x-aV.x,dy=bV.y-aV.y,lxy=Math.max(.05,Math.hypot(dx,dy)),px=-dy/lxy,py=dx/lxy;
        for(let pi=0;pi<=5;pi++){
          const u=pi/5,arch=Math.sin(u*Math.PI),wr=arch*.14*Math.sin(simTime*8.5-u*5.2);
          _grabPts[pi].set(THREE.MathUtils.lerp(aV.x,bV.x,u)+px*wr,THREE.MathUtils.lerp(aV.y,bV.y,u)+py*wr,THREE.MathUtils.lerp(aV.z,bV.z,u)+arch*.25);
        }
        for(let gi=0;gi<5;gi++){
          _dir.copy(_grabPts[gi+1]).sub(_grabPts[gi]);const dL=_dir.length();
          if(dL>1e-3){sv.grabSegs[gi].visible=true;sv.grabSegs[gi].position.copy(_grabPts[gi]).add(_grabPts[gi+1]).multiplyScalar(.5);sv.grabSegs[gi].quaternion.setFromUnitVectors(_yAxis,_dir.divideScalar(dL));sv.grabSegs[gi].scale.set(1,dL*1.04,1)}
          else sv.grabSegs[gi].visible=false;
        }
      }else{for(const s of sv.grabSegs)s.visible=false}
    }
    // Live flyswatter swing visual
    if(lastSwat&&lastSwat.force){
      const f=new THREE.Vector3(...lastSwat.force),mag=f.length();
      if(mag>.1){
        _bZ.copy(f).divideScalar(mag);
        const up=Math.abs(_bZ.z)<.92?_zAxis:new THREE.Vector3(1,0,0);
        _bX.crossVectors(up,_bZ).normalize();_bY.crossVectors(_bZ,_bX).normalize();_bM.makeBasis(_bX,_bY,_bZ);
        swatter.root.quaternion.setFromRotationMatrix(_bM);
        swatter.root.position.set(...lastSwat.pos).addScaledVector(_bZ,-.15);
        swatter.pivot.rotation.x=-.35*(1-lastSwat.u);
        swatter.burst.scale.setScalar(.8+lastSwat.u*.7);
        swatter.root.visible=true;
      }else swatter.root.visible=false;
    }else swatter.root.visible=false;
    // Wall cutaway fade
    const cx=camera.position.x,cy=camera.position.y,tx=controls.target.x,ty=controls.target.y;
    const dx=tx-cx,dy=ty-cy,len2=dx*dx+dy*dy;
    for(const wm of wallMeshes){
      let fade=false;
      if(len2>.25){
        const t=THREE.MathUtils.clamp(((wm.x-cx)*dx+(wm.y-cy)*dy)/len2,.05,.92);
        const px=cx+t*dx-wm.x,py=cy+t*dy-wm.y,cw=Math.cos(wm.yaw),sw=Math.sin(wm.yaw);
        if(Math.abs(cw*px+sw*py)<=wm.hx+.45&&Math.abs(-sw*px+cw*py)<=wm.hy+.55)fade=true;
      }
      wm.mat.opacity=fade?.22:1;
    }
    renderer.render(scene,camera);
  }
  animate();
}
main().catch(err=>{console.error(err);alert('Live Fly-Man init error: '+err.message)});
