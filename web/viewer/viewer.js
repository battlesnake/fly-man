import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {drawSupportMap} from './support-map.js';

const $=s=>document.querySelector(s);
const data=JSON.parse($('#run-data').textContent);
async function unpack(packed){
  const decoded=atob(packed.gzip), compressed=new Uint8Array(decoded.length);
  for(let i=0;i<decoded.length;i++)compressed[i]=decoded.charCodeAt(i);
  const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buffer=await new Response(stream).arrayBuffer();
  if(buffer.byteLength!==packed.bytes)throw new Error('Recorded data length mismatch');
  return Object.fromEntries(Object.entries(packed.fields).map(([key,field])=>[key,new (field.type==='u32'?Uint32Array:Float32Array)(buffer,field.offset,field.length)]));
}

async function main(){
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
  for(const descriptor of data.geometry.geoms){
    let geometry;
    if(descriptor.type==='mesh')geometry=meshGeometry.get(descriptor.mesh);
    else {geometry=new THREE.CapsuleGeometry(descriptor.size[0],descriptor.size[1]*2,4,8);geometry.rotateX(Math.PI/2)}
    const key=descriptor.rgba.join(',');
    if(!materialCache.has(key))materialCache.set(key,new THREE.MeshStandardMaterial({color:new THREE.Color().setRGB(...descriptor.rgba.slice(0,3)),roughness:.68,metalness:0,opacity:descriptor.rgba[3],transparent:descriptor.rgba[3]<1}));
    const object=new THREE.Mesh(geometry,materialCache.get(key));object.name=descriptor.name;object.position.fromArray(descriptor.position);
    const q=descriptor.quaternion_wxyz;object.quaternion.set(q[1],q[2],q[3],q[0]);bodies[descriptor.body].add(object);objects.push(object);
  }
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
  const transform=new THREE.Object3D(),a=new THREE.Vector3(),b=new THREE.Vector3(),direction=new THREE.Vector3(),zAxis=new THREE.Vector3(0,0,1);
  let selected=0,arrays=null,frame=0,time=0,playing=false,cameraMode='chase',dirty=true,lastRender=0,lastTick=performance.now(),loadingGeneration=0;
  let oldTarget=new THREE.Vector3(),pathBounds=null;
  const cache=new Map();
  const run=()=>data.runs[selected];
  const pulses=()=>{const c=run().metrics.disturbances?.config;return c?.pushes||(c?.push?[c.push]:run().metrics.perturbation?.force_y_newtons?[run().metrics.perturbation]:[])};
  const target=()=>{const p=bodies[run().pelvis].position;return new THREE.Vector3(p.x,p.y,Math.min(1.05,Math.max(.45,p.z+.15)))};
  const markDirty=()=>{dirty=true};controls.addEventListener('change',markDirty);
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
      // A fixed world-space chase offset is appropriate to these straight walks.
      camera.position.copy(current).add(new THREE.Vector3(-2.2,-2.5,1.2));controls.target.copy(current);camera.lookAt(current);
    }else if(reset){
      camera.position.copy(current).add(new THREE.Vector3(2.4,-3.2,1.1));controls.target.copy(current);controls.update();
    }else if($('#follow').checked){
      const delta=current.clone().sub(oldTarget);camera.position.add(delta);controls.target.add(delta);controls.update();
    }
    oldTarget.copy(current);updateAtmosphere();dirty=true;
  }
  function setCamera(mode){
    cameraMode=mode;controls.enabled=mode==='orbit';$('#follow').disabled=mode!=='orbit';
    for(const button of document.querySelectorAll('[data-camera]'))button.setAttribute('aria-pressed',String(button.dataset.camera===mode));
    $('#camera-hud').textContent={wide:'Fixed camera · full recorded path',chase:'Close chase · following body',orbit:'Drag to orbit · wheel to zoom · right-drag to pan'}[mode];
    updateCamera(true);
  }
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
    let offset=0;
    for(let i=1;i<bodies.length;i++){
      const parent=data.geometry.parents[i];
      if(parent===0)continue;
      for(const body of [parent,i]){const k=(frame*bodies.length+body)*3;referenceVertices.set(arrays.references.subarray(k,k+3),offset);offset+=3}
    }
    referenceGeometry.setDrawRange(0,offset/3);referenceGeometry.attributes.position.needsUpdate=true;reference.visible=$('#reference').checked;
    cylinders.visible=caps.visible=$('#muscles').checked;trail.visible=$('#trail').checked;
    const p=run().metrics.perturbation;let pushed=!!p?.force_y_newtons&&time>=p.start_seconds-1e-8&&time<p.start_seconds+p.duration_seconds-1e-8;
    forceArrow.visible=pushed&&$('#forces').checked;forceArrow.position.copy(bodies[run().pelvis].position);forceArrow.setDirection(new THREE.Vector3(0,Math.sign(p?.force_y_newtons||1),0));forceArrow.setLength(.9,.17,.09);
    windArrow.visible=false;
    let forceLabel=`Sideways push · ${p?.force_y_newtons} N`;
    if(arrays.forces){
      for(const [channel,arrow] of [[0,windArrow],[1,forceArrow]]){
        const k=frame*6+channel*3,force=new THREE.Vector3().fromArray(arrays.forces,k),magnitude=force.length();
        arrow.visible=magnitude>.05&&$('#forces').checked;
        if(magnitude>.05){const unit=force.divideScalar(magnitude),length=Math.min(1.1,.25+magnitude*.008);arrow.setDirection(unit);arrow.setLength(length,.12,.06);arrow.position.fromArray(arrays.points,k).addScaledVector(unit,-length)}
        if(channel===1){pushed=magnitude>.05;const list=pulses(),index=list.findIndex(p=>time>=p.start_seconds-1e-8&&time<p.start_seconds+p.duration_seconds-1e-8);forceLabel=`Push ${index+1}/${list.length} · ${(list[index]?.location||'pelvis').replaceAll('_',' ')} · ${magnitude.toFixed(magnitude<10?1:0)} N`}
      }
    }
    const fallen=run().metrics.physical_fall&&time>=run().metrics.physical_fall.time-1e-8;
    $('#event').textContent=fallen?'Physical fall · recording aftermath':pushed?forceLabel:run().threshold_frame!==null&&frame>=run().threshold_frame?'Pose-tracking limit crossed':windArrow.visible?'Gentle wind':'';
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
    let loaded=cache.get(next);
    if(!loaded){loaded=await unpack(data.runs[next].packed);cache.set(next,loaded);if(cache.size>2)cache.delete([...cache.keys()].find(k=>k!==next))}
    if(generation!==loadingGeneration)return;
    selected=next;arrays=loaded;$('#run').value=selected;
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
    $('#run-title').textContent=r.label;$('#run-subtitle').textContent=`${controllerLabel} · seed ${m.seed} · ${m.reference_cycles} gait cycles`;
    $('#reason').textContent=r.reason;$('#duration').textContent=r.times.at(-1).toFixed(2);$('#distance').textContent=m.pelvis_displacement[0].toFixed(2);
    $('#status').textContent=m.termination_reason==='horizon'?'Completed reference horizon':'Stopped on tracking error';$('#status').classList.toggle('failed',m.termination_reason!=='horizon');
    $('#trace').href='../../'+r.path+'/metrics.json';$('#timeline').max=r.times.length-1;
    $('#footnote').textContent=m.termination_reason==='horizon'?'Completed the configured physical tracking horizon. This is a selected example; it does not establish longer-term stability.':'Recording ends at the first tracking-limit violation. It does not show whether the controller would keep walking, recover or fall afterward.';
    if(m.diagnostic_continuation){
      $('#status').textContent=m.physical_fall?'Physical fall recorded':'Continuation · no fall detected';
      $('#status').classList.toggle('failed',!!m.physical_fall);
      $('#footnote').textContent=`Diagnostic continuation. The original tracking failure ${m.first_tracking_failure_seconds===null?'was not reached':`occurred at ${m.first_tracking_failure_seconds.toFixed(2)} s`}. The controller kept acting; this run is excluded from original benchmark completion rates. ${data.body_variant==='full'?'Articulated torso and arms; hand/arm floor collisions are absent.':'Upper body is rigid.'} Force arrows show direction/location; lengths are illustrative.`;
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
    $('#events').replaceChildren();
    function eventButton(label,at){const button=document.createElement('button');button.textContent=label;button.onclick=()=>{pause();seek(at)};$('#events').append(button)}
    pulses().forEach((push,index)=>{if(push.start_seconds<r.times.at(-1)&&!(m.disturbances?.pushes_cancelled_at_seconds!=null&&m.disturbances.pushes_cancelled_at_seconds<=push.start_seconds))eventButton(`↗ Push ${index+1} · ${push.start_seconds.toFixed(2)}–${(push.start_seconds+push.duration_seconds).toFixed(2)} s`,Math.round(push.start_seconds/m.control_dt))});
    if(r.threshold_frame!==null)eventButton(`Tracking limit · ${r.times[r.threshold_frame].toFixed(2)} s`,r.threshold_frame);
    if(m.physical_fall)eventButton(`Fall · ${m.physical_fall.time.toFixed(2)} s`,Math.round(m.physical_fall.time/m.control_dt));
    if(takeover?.takeover_time!=null)eventButton(`Teacher takeover · ${takeover.takeover_time.toFixed(2)} s`,Math.round(takeover.takeover_time/m.control_dt));
    if(!$('#events').children.length){const text=document.createElement('small');text.textContent=m.disturbances?.config.wind?'Gentle changing wind throughout the run':'No perturbation · completed horizon';$('#events').append(text)}
    $('#loading').hidden=true;seek(0,true);
  }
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
  $('#timeline').oninput=()=>{pause();seek(Number($('#timeline').value))};
  for(const id of ['muscles','reference','trail','forces'])$('#'+id).onchange=()=>seek(frame);
  $('#follow').onchange=()=>{
    const current=target();
    if($('#follow').checked){camera.position.add(current.clone().sub(controls.target));controls.target.copy(current);controls.update()}
    oldTarget.copy(current);dirty=true;
  };
  $('#chart').onclick=event=>{const rect=$('#chart').getBoundingClientRect();pause();seek((event.clientX-rect.left)/rect.width*(run().times.length-1))};
  document.addEventListener('keydown',event=>{if(['INPUT','SELECT','BUTTON'].includes(event.target.tagName))return;if(event.code==='Space'){event.preventDefault();$('#play').click()}if(event.code==='ArrowRight')$('#next').click();if(event.code==='ArrowLeft')$('#previous').click()});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  function resize(){const stage=$('#stage');renderer.setSize(stage.clientWidth,stage.clientHeight,false);camera.aspect=stage.clientWidth/stage.clientHeight;camera.updateProjectionMatrix();if(arrays){updateCamera(cameraMode==='wide');drawChart()}dirty=true}
  new ResizeObserver(resize).observe($('#stage'));resize();
  await selectRun(0);setCamera('chase');
  window.__viewer={ready:true,selectRun,seek,state:()=>({selected,frame,time,playing,cameraMode,camera:camera.position.toArray(),target:controls.target.toArray(),bodyTarget:target().toArray(),reference:reference.visible,pushVisible:forceArrow.visible,windVisible:windArrow.visible,pushOrigin:forceArrow.position.toArray(),muscleCount:cylinders.count,geometryCount:objects.length,renderer:renderer.getContext().getParameter(renderer.getContext().RENDERER)}),
    supportMap:()=>lastSupportMap,
    visibility(){updateAtmosphere();camera.updateMatrixWorld(true);const p=target(),depth=-p.clone().applyMatrix4(camera.matrixWorldInverse).z;return {ndc:p.project(camera).toArray(),fogFraction:THREE.MathUtils.clamp((depth-scene.fog.near)/(scene.fog.far-scene.fog.near),0,1)}},
    verifyFrame(index){seek(index);scene.updateMatrixWorld(true);const probe=run().probes.find(p=>p.frame===index);if(!probe)throw new Error('No probe for frame');return probe.vertices.map(p=>({expected:p.world,actual:objects[p.geom].localToWorld(new THREE.Vector3().fromArray(p.local)).toArray()}))},
    probes:()=>run().probes.map(p=>p.frame),runs:()=>data.runs.map(r=>({label:r.label,frames:r.times.length,threshold:r.threshold_frame})),
    forceSample:()=>arrays.forces?{forces:[...arrays.forces.slice(frame*6,frame*6+6)],points:[...arrays.points.slice(frame*6,frame*6+6)]}:null,
    projectVertex(geom,local){scene.updateMatrixWorld(true);return objects[geom].localToWorld(new THREE.Vector3().fromArray(local)).toArray()}};
  function animate(now){requestAnimationFrame(animate);if(now-lastRender<1000/30)return;const elapsed=Math.min(.25,(now-lastTick)/1000);lastTick=now;
    if(playing&&arrays){const duration=run().times.at(-1);let nextTime=time+elapsed*Number($('#speed').value);if(nextTime>=duration){if($('#loop').checked)nextTime=0;else{nextTime=duration;pause()}}const nextFrame=Math.min(run().times.length-1,Math.floor((nextTime+1e-8)/run().metrics.control_dt));if(nextFrame!==frame)seek(nextFrame);time=nextTime;dirty=true}
    if(dirty){updateAtmosphere();renderer.render(scene,camera);dirty=false;lastRender=now}
  }
  requestAnimationFrame(animate);
}
function showError(error){console.error(error);$('#loading').hidden=false;$('#loading').classList.add('error');$('#loading').textContent=`Viewer could not open: ${error.message}. The recorded videos remain available through the link above.`;window.__viewerError=String(error)}
main().catch(showError);
