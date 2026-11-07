import test from 'node:test';
import assert from 'node:assert/strict';
import {commandAt,horizontalError,timelineEnd} from './mobility-commands.mjs';
test('executed commands align with post-step states, including changes',()=>{
  const c={time:[0,.02,.04],executedCommands:[null,[.5,0,0],[0,-.25,0]],mechanics:{velocity:[[9,9,9],[.5,0,3],[0,0,2]]}};
  assert.equal(commandAt(c,0),null);assert.equal(horizontalError(c,0),null);
  assert.equal(horizontalError(c,1),0);assert.equal(horizontalError(c,2),.25);
  assert.deepEqual(commandAt(c,2),[0,-.25,0]);
});
test('initial-only invalid has no invented command or error',()=>{
  const c={time:[0],executedCommands:[null],mechanics:{velocity:[[0,0,0]]}};
  assert.equal(horizontalError(c,0),null);assert.equal(timelineEnd(c),.02);
  assert.throws(()=>commandAt(c,1));
});
test('missing, shifted and nonfinite commands refuse',()=>{
  for(const commands of [[[0,0,0],[0,0,0]],[null],[null,[NaN,0,0]],[null,[0,0,1]]])
    assert.throws(()=>commandAt({time:[0,.02],executedCommands:commands},1));
});
