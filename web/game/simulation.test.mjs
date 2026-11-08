import test from 'node:test';
import assert from 'node:assert/strict';
import {create,step,replay,contactAt,sensorNoise,CONTROLLER} from './simulation.mjs';
test('shared geometry leaves open door clear and glass solid',()=>{
  assert.equal(contactAt(-2.1,4.05),null);assert.equal(contactAt(0,4.05),'glass door');
  assert.notEqual(contactAt(2.1,4.05),null);
  let s={...create(1),x:0,y:3.5};for(let i=0;i<100;i++)s=step(s,{forward:1});
  assert(s.y<4);assert(s.glassContacts>0);assert.equal(s.status,'playing');
});
test('20 fixed fixture seeds exit via the opening, without glass or swatter contacts',()=>{
  for(let seed=1;seed<=20;seed++){let s=create(seed);for(let i=0;i<300;i++)s=step(s,{forward:1});
    assert.equal(s.status,'exited');assert.equal(s.glassContacts,0);assert.equal(s.swatterContacts,0);}
});
test('recorded commands reproduce every state including the complete placeholder fall',()=>{
  let s=create(17);const states=[s],inputs=[];
  for(let i=0;i<100;i++){const input={forward:.5,turn:.2,swatter:{x:s.x,y:s.y,active:i===30}};inputs.push(input);s=step(s,input);states.push(s);}
  assert.equal(s.status,'fallen');assert(s.fallAge>1);
  assert.deepEqual(replay({version:1,controller:CONTROLLER,seed:17,inputs}),states);
  assert.throws(()=>replay({version:1,controller:'learned',seed:17,inputs}));
});
test('RGB noise is seeded per tick, independent of render count',()=>{
  const pixels=new Uint8Array(64*64*4).fill(100);
  assert.deepEqual(sensorNoise(pixels,8,9),sensorNoise(pixels,8,9));
  assert.notDeepEqual(sensorNoise(pixels,8,9),sensorNoise(pixels,8,10));
  assert.equal(pixels[0],100);
});
