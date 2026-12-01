"""
Unified pedestrian crossing model in epiNgen5.

One production set is shared by every scenario. Behavioural categories are NOT separate scripts;
they differ only in the initial conditions handed to the same architecture:

    crosswalk      yes/no            (1B: no crosswalk -> self-chosen, often diagonal, path)
    lanes          narrow/wide       (1C: wide road -> crossing decomposed into two sub-goals)
    arrival        walking/standing  (momentum vs. having already stopped at the curb)
    group_size     1..4              (2A: each group member is its own agent running the same rules)
    attention      road/phone        (3A: a phone task competes with looking for traffic)
    hearing        on/off            (3B: headphones remove the auditory vehicle-detection module)
    mobility       walk/roll         (1A: rolling -> each half of the road is crossed in half the time)

Headphones are the one category that changes a module rather than a buffer value: the auditory
production system is replaced by one that registers a vehicle only on chance glances.

Hesitation/abort (2B) is not scripted: it happens when a vehicle appears while crossing and the
abort and continue productions compete under utility noise.

Timing follows the architecture: 50 ms per production cycle. Perception is implemented with the
architecture's delayed-action mechanism (a look takes VISION_CYCLES before its result is in the
buffer); traffic is an environment actor with its own production system, like the coffee machine
in the epiNgen5 tutorials. Nothing in computational_architecture/ is modified.
"""
import os
import random
import sys

_CANDIDATES = [os.environ.get('EPINGEN5_PATH', ''),                        # clone of github.com/rlwest/epiNgen5
               os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'epiNgen5'),
               os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'epiNgen5')]
sys.path.insert(0, os.path.abspath(next(c for c in _CANDIDATES
                                        if c and os.path.isdir(os.path.join(c, 'computational_architecture')))))
from computational_architecture.production_cycle import ProductionCycle  # noqa: E402

MS_PER_CYCLE = 50
VISION_CYCLES = 4        # ~200 ms from deciding to look to having the gap estimate in the buffer
HEARING_CYCLES = 2       # ~100 ms for an audible vehicle to register
WAIT_CYCLES = 20         # ~1 s before a waiting pedestrian re-checks the road
TRAFFIC_CYCLES = 30      # traffic situation is redrawn every 1.5 s (random phase per run)
CROSS_HALF_CYCLES = 40   # ~2 s to walk half of the road (walking); rolling agents are faster
GLANCE_P = 0.25          # headphones: chance per 100 ms that a glance registers a threatening vehicle

# Utilities. U_wait = 0 is the reference and utility noise has s.d. NOISE (both fixed).
# Only three values are estimated from data (see validate_jaad.py):
#   U_cross        utility of stepping out when the perceived gap is large (mid-block)
#   B_crosswalk    added when a crosswalk gives the pedestrian right of way
#   U_keep_walking added when the pedestrian arrives walking (not breaking stride)
# The rest are fixed a priori:
#   GAP_PENALTY    a perceived small gap lowers crossing utility by 4 noise s.d. (gap acceptance
#                  is driven mainly by the perceived gap; Oxley et al. 2005, Lobjois & Cavallo 2007)
#   follow         seeing a group member step out is treated as evidence equivalent to perceiving a
#                  large gap oneself: follow has the utility of crossing on a large gap at that
#                  location (U_cross, plus B_crosswalk at a crosswalk); ignore has U_wait
DEFAULT_PARAMS = {
    'U_cross': 1.0,
    'B_crosswalk': 2.0,
    'U_keep_walking': 1.5,
    'GAP_PENALTY': 4.0,
    'U_wait': 0.0,
    'U_abort': 0.5,             # non-yielding vehicle noticed while on the road: go back
    'U_continue': 1.0,          # ... or keep going (usually the safer choice once committed)
    'U_look': 2.0,              # look for traffic
    'U_phone': 4.6,             # keep using the phone instead (only matches when attention = phone).
                                # U_look + 2.6 gives P(look) ~ 0.03/cycle, i.e. ~1.5 s extra before the
                                # first look, matching the phone-conversation delay of Neider et al. (2010)
    'P_gap_large': 0.5,         # traffic actor: probability that a new traffic situation is a large gap
    'P_yield_cw': 0.9,          # driver arriving while a pedestrian is on the road yields: crosswalk
    'P_yield_mb': 0.6,          # ... mid-block
    'NOISE': 1.0,
}


def _agent_productions(a, p):
    """Procedural memory for agent `a`. Every agent in every scenario gets exactly this rule set."""
    wm = f'{a}_wm'
    prods = []

    def add(name, matches, action, utility, negations=None, delayed_action=None):
        prod = {'name': name, 'matches': matches, 'negations': negations or {},
                'utility': utility, 'base_utility': utility, 'action': action, 'report': name,
                'agent': a}
        if delayed_action:
            prod['delayed_action'] = delayed_action
        prods.append(prod)

    def log(m, text):
        m['trace'].append((m['clock'][0], a, text))

    # ---------- perception: looking (visual module, delayed action) ----------
    def look(m):
        m[wm]['goal']['state'] = 'looking'
        log(m, 'looks for traffic')
        return VISION_CYCLES

    def look_done(m):
        road = m['environment']['road']
        m[wm]['percept']['gap'] = road['gap']
        if m[wm]['goal']['state'] == 'looking':
            m[wm]['goal']['state'] = 'deciding'
        log(m, f"sees gap={road['gap']}")

    for st in ('approaching', 'at_curb', 'recheck'):
        add(f'look_{st}', {wm: {'goal': {'state': st}}}, look, p['U_look'],
            delayed_action=look_done)

    # ---------- attention: a phone task competes with looking (3A) ----------
    def use_phone(m):
        m[wm]['phone']['glances'] += 1
        log(m, 'keeps using phone')

    for st in ('approaching', 'at_curb', 'recheck'):
        add(f'use_phone_{st}', {wm: {'goal': {'state': st}, 'attention': {'mode': 'phone'}}},
            use_phone, p['U_phone'])

    # ---------- decision: cross or wait (competing productions, noisy utilities) ----------
    def start_crossing(label):
        def act(m):
            m[wm]['goal']['state'] = 'crossing_1'
            m[wm]['goal']['started'] = m['clock'][0]
            m[wm]['goal']['gap_at_start'] = m['environment']['road']['gap']
            _announce_step_out(m, a)
            log(m, f'starts crossing ({label})')
            return _half_cycles(m, wm)
        return act

    def reach_half(m):
        g = m[wm]['goal']
        if g['state'] != 'crossing_1':
            return
        g['state'] = 'midpoint'
        log(m, 'reaches middle of road')

    for cw, tag in (('yes', 'cw'), ('no', 'mb')):
        u_large = p['U_cross'] + (p['B_crosswalk'] if cw == 'yes' else 0.0)
        for gap in ('large', 'small'):
            add(f'cross_{tag}_{gap}',
                {wm: {'goal': {'state': 'deciding'}, 'percept': {'gap': gap}},
                 'environment': {'road': {'crosswalk': cw}}},
                start_crossing(f'{tag}, gap {gap}'), u_large - (p['GAP_PENALTY'] if gap == 'small' else 0.0),
                delayed_action=reach_half)
        add(f'keep_walking_{tag}',
            {wm: {'goal': {'state': 'deciding'}, 'percept': {'gap': 'large'}, 'self': {'arrival': 'walking'}},
             'environment': {'road': {'crosswalk': cw}}},
            start_crossing('keeps walking'), u_large + p['U_keep_walking'], delayed_action=reach_half)

    def wait(m):
        m[wm]['goal']['state'] = 'waiting'
        m[wm]['self']['arrival'] = 'standing'   # once stopped, momentum is gone
        log(m, 'waits')
        return WAIT_CYCLES

    def wait_done(m):
        if m[wm]['goal']['state'] == 'waiting':
            m[wm]['goal']['state'] = 'recheck'

    add('wait', {wm: {'goal': {'state': 'deciding'}}}, wait, p['U_wait'], delayed_action=wait_done)

    # ---------- social: a group member steps out (2A) ----------
    # Seeing a member step out writes percept.others = 'stepped_out'. This triggers ONE competition
    # between follow (treated like perceiving a large gap oneself: same utility as crossing on a
    # large gap at this location) and ignore (utility of waiting). No separate social parameter.
    def follow(m):
        m[wm]['goal']['state'] = 'crossing_1'
        m[wm]['goal']['started'] = m['clock'][0]
        m[wm]['goal']['gap_at_start'] = m['environment']['road']['gap']
        m[wm]['percept']['others'] = 'none'
        _announce_step_out(m, a)
        log(m, 'follows group member without own check')
        return _half_cycles(m, wm)

    def ignore_others(m):
        m[wm]['percept']['others'] = 'none'
        log(m, 'does not follow')

    for cw, tag in (('yes', 'cw'), ('no', 'mb')):
        u_large = p['U_cross'] + (p['B_crosswalk'] if cw == 'yes' else 0.0)
        for st in PRE_ROAD:
            add(f'follow_{tag}_{st}', {wm: {'goal': {'state': st}, 'percept': {'others': 'stepped_out'}},
                                       'environment': {'road': {'crosswalk': cw}}},
                follow, u_large, delayed_action=reach_half)
    for st in PRE_ROAD:
        add(f'ignore_others_{st}', {wm: {'goal': {'state': st}, 'percept': {'others': 'stepped_out'}}},
            ignore_others, p['U_wait'])

    # ---------- on the road: a vehicle appears -> abort vs continue (2B) ----------
    def vehicle_noticed(m):
        m[wm]['goal']['state'] = 'threat'
        log(m, 'notices vehicle while on road')

    add('notice_threat', {wm: {'goal': {'state': 'crossing_1'}, 'hearing': {'vehicle': 'heard'}}},
        vehicle_noticed, 5.0)

    def abort(m):
        m[wm]['goal']['state'] = 'waiting'
        m[wm]['goal']['aborts'] += 1
        m[wm]['goal']['started'] = None
        m[wm]['hearing']['vehicle'] = 'none'
        log(m, 'ABORTS, steps back')
        return WAIT_CYCLES

    def carry_on(m):
        m[wm]['goal']['state'] = 'crossing_1'
        m[wm]['hearing']['vehicle'] = 'none'
        log(m, 'continues across')

    add('abort', {wm: {'goal': {'state': 'threat'}}}, abort, p['U_abort'], delayed_action=wait_done)
    add('continue', {wm: {'goal': {'state': 'threat'}}}, carry_on, p['U_continue'])

    # ---------- wide roads: second half is a new sub-goal (1C) ----------
    def finish(m):
        m[wm]['goal']['state'] = 'crossed'
        log(m, 'reaches far side')

    add('finish_narrow', {wm: {'goal': {'state': 'midpoint'}}, 'environment': {'road': {'lanes': 'narrow'}}},
        finish, 5.0)

    def median_check(m):
        m[wm]['goal']['state'] = 'median'
        log(m, 'stops at median, new sub-goal: second half')
        return VISION_CYCLES

    def median_seen(m):
        m[wm]['percept']['gap2'] = m['environment']['road']['gap']
        m[wm]['goal']['state'] = 'median_decide'

    add('median_check', {wm: {'goal': {'state': 'midpoint'}}, 'environment': {'road': {'lanes': 'wide'}}},
        median_check, 5.0, delayed_action=median_seen)
    def second_half(m):
        m[wm]['goal']['state'] = 'crossing_2'
        log(m, 'crosses second half')
        return _half_cycles(m, wm)

    add('cross_second_half', {wm: {'goal': {'state': 'median_decide'}, 'percept': {'gap2': 'large'}}},
        second_half, p['U_cross'], delayed_action=finish)

    def hold_median(m):
        m[wm]['goal']['state'] = 'median'
        log(m, 'holds at median')
        return WAIT_CYCLES // 2

    add('hold_median', {wm: {'goal': {'state': 'median_decide'}}}, hold_median, p['U_wait'],
        delayed_action=median_seen)
    return prods


PRE_ROAD = ('approaching', 'at_curb', 'looking', 'deciding', 'waiting', 'recheck')
ON_ROAD = ('crossing_1', 'threat', 'midpoint', 'median', 'median_decide', 'crossing_2')


def _half_cycles(m, wm):
    return CROSS_HALF_CYCLES if m[wm]['self']['mobility'] == 'walk' else CROSS_HALF_CYCLES // 2


def _agents(m):
    return [k for k in m if k.endswith('_wm')]


def _announce_step_out(m, a):
    """Group members who are still at the curb see agent `a` step out."""
    for k in _agents(m):
        if k != f'{a}_wm' and m[k]['goal']['state'] in PRE_ROAD:
            m[k]['percept']['others'] = 'stepped_out'


def _someone_on_road(m):
    return any(m[k]['goal']['state'] in ON_ROAD for k in _agents(m))


def _hearing_productions(a):
    """Auditory module: registers a vehicle while the agent is on the road. Absent with headphones (3B)."""
    wm = f'{a}_wm'

    def hear(m):
        m[wm]['hearing']['vehicle'] = 'heard'

    return [{'name': 'hear_vehicle', 'matches': {wm: {'goal': {'state': 'crossing_1'}, 'hearing': {'vehicle': 'none'}},
                                                  'environment': {'road': {'threat': True}}},
             'negations': {}, 'utility': 1, 'base_utility': 1, 'action': hear, 'report': 'hear'}]


def _visual_threat_productions(a):
    """Without hearing, a vehicle on the road is only noticed if the agent happens to look (slower)."""
    wm = f'{a}_wm'

    def see(m):
        if random.random() < GLANCE_P:
            m[wm]['hearing']['vehicle'] = 'heard'

    return [{'name': 'glance_for_vehicle', 'matches': {wm: {'goal': {'state': 'crossing_1'}, 'hearing': {'vehicle': 'none'}},
                                                        'environment': {'road': {'threat': True}}},
             'negations': {}, 'utility': 1, 'base_utility': 1, 'action': see, 'report': 'glance'}]


def _traffic_productions(p):
    """Environment actor: the traffic stream. Every TRAFFIC_CYCLES it draws a new gap (large with
    probability P_gap_large). If the new gap is small while a pedestrian is on the road, the arriving
    driver yields with probability P_yield (higher at a crosswalk); otherwise it is a threat the
    pedestrian may hear or see."""
    def new_gap(m):
        road = m['environment']['road']
        road['gap'] = 'large' if random.random() < p['P_gap_large'] else 'small'
        p_yield = p['P_yield_cw'] if road['crosswalk'] == 'yes' else p['P_yield_mb']
        road['threat'] = (_someone_on_road(m) and road['gap'] == 'small'
                          and random.random() > p_yield)
    return [{'name': 'traffic', 'matches': {'environment': {'road': {'gap': '*'}}}, 'negations': {},
             'utility': 1, 'base_utility': 1, 'action': new_gap, 'report': 'traffic'}]


def build(scenario, params=None):
    """Assemble memories and production systems for one scenario (a dict of initial conditions)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    n = max(1, min(int(scenario.get('group_size', 1)), 4))
    mobility = scenario.get('mobility', 'walk')
    memories = {
        'environment': {
            'road': {'crosswalk': scenario.get('crosswalk', 'yes'), 'lanes': scenario.get('lanes', 'narrow'),
                     'gap': 'large' if random.random() < p['P_gap_large'] else 'small', 'threat': False},
        },
        'trace': [], 'clock': [0],
    }
    systems, resets = {}, {}
    for i in range(n):
        a = f'p{i}'
        focal = i == 0
        memories[f'{a}_wm'] = {
            'goal': {'state': 'approaching' if scenario.get('arrival', 'walking') == 'walking' else 'at_curb',
                     'started': None, 'aborts': 0, 'gap_at_start': None},
            'percept': {'gap': 'unknown', 'gap2': 'unknown', 'others': 'none'},
            'attention': {'mode': scenario.get('attention', 'road') if focal else 'road'},
            'phone': {'glances': 0},
            'hearing': {'vehicle': 'none'},
            'self': {'arrival': scenario.get('arrival', 'walking'), 'in_group': 'yes' if n > 1 else 'no',
                     'mobility': mobility if focal else 'walk'},
        }
        systems[f'{a}_procedural'] = [_agent_productions(a, p), 0]
        resets[f'{a}_procedural'] = 1
        hears = not (focal and scenario.get('hearing', 'on') == 'off')
        systems[f'{a}_auditory'] = [_hearing_productions(a) if hears else _visual_threat_productions(a), 0]
        resets[f'{a}_auditory'] = HEARING_CYCLES
    # random phase: the traffic clock is not synchronized with the pedestrian's arrival
    systems['traffic'] = [_traffic_productions(p), random.randint(1, TRAFFIC_CYCLES)]
    resets['traffic'] = TRAFFIC_CYCLES
    return memories, systems, resets, p


def _add_utility_noise(systems, s):
    for plist, _ in systems.values():
        for prod in plist:
            prod['utility'] = prod['base_utility'] + random.gauss(0, s)


def simulate(scenario, params=None, horizon_s=6.0, trace=False):
    """Run one stochastic episode. Returns a summary for the focal agent (p0)."""
    memories, systems, resets, p = build(scenario, params)
    ps = ProductionCycle()
    max_cycles = int(horizon_s * 1000 / MS_PER_CYCLE)
    wm = memories['p0_wm']
    decided_at = None
    exposed = unnoticed = 0
    threat_onset = noticed_at = None
    for c in range(1, max_cycles + 1):
        memories['clock'][0] = c
        _add_utility_noise(systems, p['NOISE'])
        matched = ps.match_productions(memories, systems)
        ps.execute_actions(memories, matched, systems, resets)
        if decided_at is None and wm['goal']['started'] is not None:
            decided_at = wm['goal']['started']
        if wm['goal']['state'] == 'crossing_1' and memories['environment']['road']['threat']:
            exposed += 1
            if wm['hearing']['vehicle'] == 'none':
                unnoticed += 1
            if threat_onset is None:
                threat_onset = c
        if threat_onset is not None and noticed_at is None and wm['goal']['state'] == 'threat':
            noticed_at = c
        if wm['goal']['state'] == 'crossed':
            break
    out = {
        'crossed': wm['goal']['started'] is not None,       # JAAD's label: did the pedestrian cross
        'completed': wm['goal']['state'] == 'crossed',
        'onset_s': decided_at * MS_PER_CYCLE / 1000 if decided_at else None,
        'aborts': wm['goal']['aborts'],
        'phone_glances': wm['phone']['glances'],
        'median_stop': any(t[1] == 'p0' and 'median' in t[2] for t in memories['trace']),
        'followed': any(t[1] == 'p0' and 'follows' in t[2] for t in memories['trace']),
        'first_look_s': next((c * MS_PER_CYCLE / 1000 for c, a, t in memories['trace']
                              if a == 'p0' and t == 'looks for traffic'), None),
        'small_gap_start': wm['goal']['gap_at_start'] == 'small',
        'exposed_s': exposed * MS_PER_CYCLE / 1000,
        'unnoticed_s': unnoticed * MS_PER_CYCLE / 1000,
        'threat_s': None if threat_onset is None else threat_onset * MS_PER_CYCLE / 1000,
        'detect_latency_s': None if noticed_at is None else (noticed_at - threat_onset) * MS_PER_CYCLE / 1000,
    }
    if trace:
        out['trace'] = [(round(c * MS_PER_CYCLE / 1000, 2), a, t) for c, a, t in memories['trace']]
    return out


if __name__ == '__main__':
    random.seed(1)
    demo = {'crosswalk': 'no', 'arrival': 'walking', 'group_size': 1, 'attention': 'phone', 'lanes': 'wide'}
    r = simulate(demo, trace=True, horizon_s=15)
    for t in r['trace']:
        print(f'{t[0]:6.2f}s  {t[1]}  {t[2]}')
    print({k: v for k, v in r.items() if k != 'trace'})
