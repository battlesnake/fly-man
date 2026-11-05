// Recorded mechanics only; this display never solves contacts or directs a foot.
export function supportSnapshot(row){
  const b=row?.aligned_balance;
  if(!['aligned-centroidal-v1','gpu-state-cpu-kinematics-v1'].includes(b?.measurement_version)||!b?.contact_solver||!b?.targets||!b?.feet)return {available:false};
  const contact=b.contact_solver;
  const xy=p=>p&&p.length>=2&&p.slice(0,2).every(Number.isFinite)?p.slice(0,2):null;
  const com=xy(b.com_world);
  if(!com)return {available:false};
  const contactAvailable=contact.available!==false;
  return {available:true,time:row.time,com,
    feet:Object.fromEntries(['r','l'].map(side=>[side,{point:xy(b.feet[side].position_world),
      load:contactAvailable?b.feet[side].normal_force_newtons:null,loaded:contactAvailable&&b.feet[side].contact}])),
    contactAvailable,hull:contactAvailable?(contact.support_hull_xy_m||[]).map(xy).filter(Boolean):[],
    cop:contactAvailable?xy(contact.centre_of_pressure_world_m):null,
    braking:b.targets.pendulum_approximation_valid?xy(b.targets.braking_cmp_world_xy_m):null,
    momentumError:xy(b.targets.horizontal_momentum_error_kg_m_s),
    contactAgeMs:contactAvailable?(row.time-contact.time)*1000:null};
}

export function drawSupportMap(canvas,row){
  const snapshot=supportSnapshot(row),width=Math.max(160,canvas.clientWidth),height=210,dpr=Math.min(globalThis.devicePixelRatio||1,2);
  canvas.style.height=height+'px';canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.fillStyle='#0b151d';c.fillRect(0,0,width,height);
  c.font='11px system-ui';c.fillStyle='#bacbd5';
  if(!snapshot.available){c.fillText('Aligned COM/contact measurements were not recorded for this run.',12,30);return snapshot}
  const points=[...Object.values(snapshot.feet).map(f=>f.point),...snapshot.hull,snapshot.cop,snapshot.braking].filter(Boolean);
  const radius=Math.max(.35,...points.flatMap(p=>p.map((v,i)=>Math.abs(v-snapshot.com[i]))))*1.2;
  const scale=Math.min(width-70,height-50)/(2*radius),centre=[width/2,height/2];
  const project=p=>[centre[0]+(p[0]-snapshot.com[0])*scale,centre[1]-(p[1]-snapshot.com[1])*scale];
  c.strokeStyle='#344b59';c.lineWidth=1;c.beginPath();c.moveTo(15,centre[1]);c.lineTo(width-15,centre[1]);c.moveTo(centre[0],18);c.lineTo(centre[0],height-18);c.stroke();
  c.fillText('+X forward',width-78,centre[1]-7);c.fillText('+Y',centre[0]+5,17);
  if(snapshot.hull.length){
    c.beginPath();snapshot.hull.forEach((p,i)=>{const [x,y]=project(p);i?c.lineTo(x,y):c.moveTo(x,y)});
    if(snapshot.hull.length>2)c.closePath();c.fillStyle='#7be1ca30';c.strokeStyle='#7be1ca';c.lineWidth=2;c.fill();c.stroke();
    for(const p of snapshot.hull){const [x,y]=project(p);c.fillStyle='#7be1ca';c.fillRect(x-1.5,y-1.5,3,3)}
  }
  for(const [side,foot] of Object.entries(snapshot.feet)){
    if(!foot.point)continue;const [x,y]=project(foot.point);c.strokeStyle=side==='r'?'#7be1ca':'#f2bf78';c.fillStyle=c.strokeStyle;
    c.beginPath();c.arc(x,y,4,0,Math.PI*2);foot.loaded?c.fill():c.stroke();
    c.fillText(`${side.toUpperCase()} ${Number.isFinite(foot.load)?foot.load.toFixed(0)+' N':'load unavailable'}`,x+7,y+13);
  }
  const mark=(point,color,kind)=>{if(!point)return;const [x,y]=project(point);c.strokeStyle=color;c.fillStyle=color;c.lineWidth=2;c.beginPath();
    if(kind==='cross'){c.moveTo(x-5,y-5);c.lineTo(x+5,y+5);c.moveTo(x-5,y+5);c.lineTo(x+5,y-5);c.stroke()}
    else if(kind==='diamond'){c.moveTo(x,y-6);c.lineTo(x+6,y);c.lineTo(x,y+6);c.lineTo(x-6,y);c.closePath();c.stroke()}
    else{c.arc(x,y,4,0,Math.PI*2);c.fill()}};
  mark(snapshot.cop,'#91bfff','cross');mark(snapshot.braking,'#f0958b','diamond');mark(snapshot.com,'#ffffff','circle');
  c.fillStyle='#bacbd5';c.fillText('● COM   × CoP   ◇ braking CMP',12,height-7);
  const bar=.1*scale;c.strokeStyle='#bacbd5';c.beginPath();c.moveTo(12,26);c.lineTo(12+bar,26);c.stroke();c.fillText('0.1 m',12,17);
  return {...snapshot,metresPerPixel:1/scale,centre,projected:{
    com:project(snapshot.com),feet:Object.fromEntries(Object.entries(snapshot.feet).map(([s,f])=>[s,f.point?project(f.point):null])),
    cop:snapshot.cop?project(snapshot.cop):null,braking:snapshot.braking?project(snapshot.braking):null}};
}
