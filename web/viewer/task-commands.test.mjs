import assert from 'node:assert/strict';
import test from 'node:test';
import {commandedVelocity, commandedVelocityError} from './mechanics.js';

test('old walking galleries retain their original target',()=>{
  assert.deepEqual(commandedVelocity({}),[1,0,0]);
  assert.equal(commandedVelocityError({},[1,0,0]),0);
});
test('stop, slow and lateral commands use the actual vector',()=>{
  assert.equal(commandedVelocityError({commandedVelocity:[0,0,0]},[.5,0,0]),.5);
  assert.equal(commandedVelocityError({commandedVelocity:[.5,0,0]},[.5,0,0]),0);
  assert.equal(commandedVelocityError({commandedVelocity:[0,1,0]},[0,1,0]),0);
});
test('malformed command is refused instead of silently displaying walking',()=>{
  for(const value of [[0,0],[0,0,NaN], 'stop', [Infinity,0,0]])
    assert.throws(()=>commandedVelocity({commandedVelocity:value}),/finite/);
});
