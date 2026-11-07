"""Prospective paired mobility cases; requested commands are not physical results."""
import copy
import math

import numpy as np

from human_fly.mobility_curriculum import DIRECTIONS, DT, HORIZON, MAX_ACCELERATION

SPEEDS = (.25, .35, .5, .65, .75)
FAMILIES = ('stop', 'forward', 'backward', 'left', 'right', 'transitions')
GATES = dict(minimum_survivors_per_family=80, minimum_successes_per_family=80,
             numerical_invalids_allowed=0, horizon_seconds=30.,
             terminal_window_seconds=5., moving_velocity_error_m_s=.15,
             stop_velocity_error_m_s=.10, transition_continuous_tracking_seconds=.5)


def constant_program(velocity):
    return dict(version='mobility-evaluation-command-v1', initial_velocity=list(velocity),
                horizon_ticks=HORIZON, segments=[])


def transition_program(pair):
    if type(pair) is not int or not 0 <= pair < 100:
        raise ValueError('Expected one of the100 paired development starts')
    a, b = (.35, .65) if (pair//5) % 2 == 0 else (.65, .35)
    choices = (
        ('forward-stop-forward', [(a,0.), (0.,0.), (b,0.)]),
        ('forward-back-forward', [(a,0.), (-b,0.), (a,0.)]),
        ('left-right-left', [(0.,a), (0.,-b), (0.,a)]),
        ('change-speed-return', [(.25,0.), (.75,0.), (.25,0.)]),
        ('forward-left-forward', [(a,0.), (0.,b), (a,0.)]))
    label, goals = choices[pair % 5]
    program = constant_program(goals[0])
    tick = 250  # Five seconds initially; failure before a change remains failure.
    for source, target in zip(goals, goals[1:]):
        delta = np.linalg.norm(np.asarray(target)-source)
        length = max(25, math.ceil(1.875*delta/MAX_ACCELERATION/DT))
        end = tick+length
        assert end+300 <= HORIZON
        program['segments'].append(dict(start_tick=tick, end_tick=end,
            source_velocity=list(source), destination_velocity=list(target),
            hold_end_tick=end+300))
        tick = end+300  # Six-second hold before the next command change.
    # The last hold lasts until the declared physical horizon.
    program['segments'][-1]['hold_end_tick'] = HORIZON
    return label, program


def program_velocity(program, tick):
    if type(tick) is not int or not 0 <= tick <= HORIZON:
        raise ValueError('Command index outside declared horizon')
    velocity = np.array(program['initial_velocity'], dtype=np.float64)
    for segment in program['segments']:
        if tick < segment['start_tick']: break
        source = np.array(segment['source_velocity'])
        target = np.array(segment['destination_velocity'])
        u = min(1., (tick-segment['start_tick'])/(segment['end_tick']-segment['start_tick']))
        fraction = u**3*(10.+u*(-15.+6.*u))
        velocity = source+fraction*(target-source)
    return velocity.astype(np.float32)


def case_matrix(original):
    if original['horizon_seconds'] != 30. or len(original['cases']) != 500:
        raise ValueError('Require the existing opened500-case30s development matrix')
    starts = sorted([c for c in original['cases'] if c['condition']=='calm'], key=lambda c:c['pair'])
    if ([c['pair'] for c in starts] != list(range(100)) or
            any(c['source_seed'] != 40+c['pair']//10 or c['pulses'] for c in starts)):
        raise ValueError('Unexpected paired development families or disturbance schedule')
    cases = []
    for family in FAMILIES:
        for start in starts:
            row = copy.deepcopy(start)
            pair = start['pair']
            speed = 0. if family == 'stop' else SPEEDS[pair % len(SPEEDS)]
            if family == 'transitions':
                pattern, program = transition_program(pair)
                speed = None
            else:
                direction = (0.,0.) if family == 'stop' else DIRECTIONS[family]
                program = constant_program([speed*x for x in direction])
                pattern = 'constant'
            row.update(id=f'{family}-{pair:03d}', original_case_id=start['id'],
                       mobility_family=family, requested_speed=speed,
                       transition_pattern=pattern, command_program=program)
            cases.append(row)
    return dict(version='mobility-acquisition-cases-v1', horizon_seconds=30.,
                declared_before_endpoint_physics=True, cases=cases, gates=GATES,
                interpolation_speeds=[.35,.65], source_families=list(range(40,50)),
                interpretation='600 paired development cases from10 source families; no final tests or performance evidence.')
