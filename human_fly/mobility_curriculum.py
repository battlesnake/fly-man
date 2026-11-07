"""Causal velocity-goal programs for a separate mobility acquisition experiment.

These are requested movements, never achieved motion or retimed demonstrations.
Changing the program must not reset the physical body or its fall monitor.
"""
import math

import numpy as np

VERSION = 'mobility-velocity-curriculum-v1'
DT = .02
HORIZON = 1500
ACQUISITION_ROWS = 65536
TOTAL_ROWS = 131072
RESET_SEED = 71107205
SPEEDS = (.25, .5, .75)
DIRECTIONS = {'forward': (1., 0.), 'backward': (-1., 0.),
              'left': (0., 1.), 'right': (0., -1.)}
GOALS = [('stop', 0., (0., 0.))] + [
    (name, speed, tuple(speed*x for x in direction))
    for name, direction in DIRECTIONS.items() for speed in SPEEDS]
MAX_ACCELERATION = .6  # Bound on requested velocity change, not bodily acceleration.


def integer(value, name, upper):
    if type(value) is not int or not 0 <= value < upper:
        raise ValueError(f'{name} must be an integer in [0, {upper})')
    return value


def reset_case(episode):
    integer(episode, 'episode', TOTAL_ROWS)
    rng = np.random.default_rng(RESET_SEED + episode)
    name, speed, velocity = GOALS[episode % len(GOALS)]
    return dict(episode=episode, seed=int(rng.integers(10, 40)),
                index=int(rng.integers(50, 301)), pulse=None,
                movement=name, requested_speed=speed, velocity=list(velocity))


def make_program(episode, start_learning_rows):
    integer(episode, 'episode', TOTAL_ROWS)
    integer(start_learning_rows, 'start_learning_rows', TOTAL_ROWS + 1)
    phase = 'isolated' if start_learning_rows < ACQUISITION_ROWS else 'transitions'
    first = episode % len(GOALS)
    segments = []
    if phase == 'transitions':
        rng = np.random.default_rng(RESET_SEED + 1000000 + episode)
        tick, current = 10, first  # Early exposure, after .2 s, never a reset.
        while tick < HORIZON:
            other = int(rng.integers(len(GOALS) - 1))
            if other >= current:
                other += 1
            a, b = np.array(GOALS[current][2]), np.array(GOALS[other][2])
            # The maximum derivative of quintic smoothstep on [0,1] is 1.875.
            length = max(25, math.ceil(1.875*np.linalg.norm(b-a)/MAX_ACCELERATION/DT))
            if tick + length > HORIZON:
                break  # No claimed completed transition beyond the episode horizon.
            segments.append(dict(start_tick=tick, end_tick=tick+length,
                                 source_goal=current, destination_goal=other))
            tick += length + 100  # Two seconds at the destination before the next ramp.
            current = other
    return dict(version=VERSION, episode=episode, start_learning_rows=start_learning_rows,
                phase=phase, initial_goal=first, horizon_ticks=HORIZON, segments=segments)


def validate_program(program):
    if program != make_program(program['episode'], program['start_learning_rows']):
        raise ValueError('Changed mobility program or curriculum identity')


def velocity_at(program, tick):
    integer(tick, 'tick', HORIZON + 1)
    value = np.array(GOALS[program['initial_goal']][2], dtype=np.float64)
    for item in program['segments']:
        if tick < item['start_tick']:
            break
        a = np.array(GOALS[item['source_goal']][2])
        b = np.array(GOALS[item['destination_goal']][2])
        u = min(1., (tick-item['start_tick'])/(item['end_tick']-item['start_tick']))
        blend = u*u*u*(10.+u*(-15.+6.*u))
        value = a + blend*(b-a)
    return value.astype(np.float32)


def exposure(program, start_tick, end_tick):
    """Count actually reached command intervals; no survival/success inference."""
    integer(start_tick, 'start_tick', HORIZON + 1)
    integer(end_tick, 'end_tick', HORIZON + 1)
    if end_tick < start_tick:
        raise ValueError('Reversed recorded interval')
    return dict(phase=program['phase'], start_tick=start_tick, end_tick=end_tick,
                scheduled_transitions=len(program['segments']),
                ramp_intervals=sum(max(0, min(end_tick, s['end_tick']) -
                                       max(start_tick, s['start_tick'])) for s in program['segments']),
                completed_command_ramps=sum(start_tick < s['end_tick'] <= end_tick
                                            for s in program['segments']))
