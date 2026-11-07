// Post-step states are paired with the command executed over the preceding interval.
export function commandAt(clip, frame) {
  if (!Number.isInteger(frame) || frame < 0 || frame >= clip.time.length)
    throw new Error('Invalid recorded frame');
  if (clip.executedCommands.length !== clip.time.length || clip.executedCommands[0] !== null)
    throw new Error('Initial state must have no executed command');
  const goal = clip.executedCommands[frame];
  if (frame === 0) return null;
  if (!Array.isArray(goal) || goal.length !== 3 || !goal.every(Number.isFinite) || goal[2] !== 0)
    throw new Error('Expected a finite horizontal executed command');
  return goal;
}

export function horizontalError(clip, frame) {
  const goal = commandAt(clip, frame);
  return goal === null ? null : Math.hypot(...clip.mechanics.velocity[frame].slice(0,2).map((v,i)=>v-goal[i]));
}

export function timelineEnd(clip) { return Math.max(.02, clip.time.at(-1)); }
