"""
Scenario experiments: the SAME production set, run under the initial conditions of each taxonomy
category. Utilities are the mean of the parameters estimated in the JAAD cross-validation folds
(results/jaad_validation.json); timing, phone and hearing parameters are fixed a priori.

Each scenario is run N times; outputs are distributions, not single hand-set cycle counts.
"""
import csv
import json
import os
import random
import statistics as st
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
import pedestrian_model as pm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
N = 2000
HORIZON = 10.0

BASE = {'crosswalk': 'yes', 'arrival': 'standing', 'group_size': 1, 'lanes': 'narrow',
        'attention': 'road', 'hearing': 'on', 'mobility': 'walk'}
SCENARIOS = [
    ('Baseline', {}),
    ('1A Rolling', {'mobility': 'roll'}),
    ('1B No crosswalk', {'crosswalk': 'no'}),
    ('1C Wide road', {'lanes': 'wide'}),
    ('2A Group of 3', {'group_size': 3}),
    ('3A Phone', {'attention': 'phone'}),
    ('3B Headphones', {'hearing': 'off'}),
    ('3A + 1B Phone, no crosswalk', {'attention': 'phone', 'crosswalk': 'no'}),
    ('2A + 1B Group, no crosswalk', {'group_size': 3, 'crosswalk': 'no'}),
]


def _run(args):
    scen, params, seed = args
    random.seed(seed)
    return pm.simulate(scen, params, horizon_s=HORIZON)


def q(xs, f):
    return round(st.quantiles(xs, n=4)[f], 2) if len(xs) >= 4 else None


def main():
    val = json.load(open(os.path.join(RES, 'jaad_validation.json')))
    free = [k for k in val['fold_params'][0] if k != 'train_logloss']
    params = {k: st.mean(fp[k] for fp in val['fold_params']) for k in free}
    rows = []
    with Pool() as pool:
        for name, delta in SCENARIOS:
            scen = {**BASE, **delta}
            out = pool.map(_run, [(scen, params, 7_000_000 + i) for i in range(N)], chunksize=50)
            crossed = [o for o in out if o['crossed']]
            onsets = [o['onset_s'] for o in crossed]
            looks = [o['first_look_s'] for o in out if o['first_look_s'] is not None]
            exposed = [o for o in out if o['exposed_s'] > 0]
            rows.append({
                'scenario': name,
                'p_cross_10s': round(len(crossed) / N, 3),
                'onset_median_s': round(st.median(onsets), 2) if onsets else None,
                'onset_q1_s': q(onsets, 0), 'onset_q3_s': q(onsets, 2),
                'first_look_median_s': round(st.median(looks), 2) if looks else None,
                'first_look_mean_s': round(st.mean(looks), 2) if looks else None,
                'p_small_gap_start': round(sum(o['small_gap_start'] for o in crossed) / max(len(crossed), 1), 3),
                'p_abort': round(sum(o['aborts'] > 0 for o in out) / N, 3),
                'p_median_stop': round(sum(o['median_stop'] for o in out) / N, 3),
                'p_followed': round(sum(o['followed'] for o in crossed) / max(len(crossed), 1), 3),
                'p_exposed': round(len(exposed) / N, 3),
                'p_threat': round(sum(o['threat_s'] is not None for o in out) / N, 3),
                'p_never_noticed': round(sum(o['threat_s'] is not None and o['detect_latency_s'] is None for o in out) /
                                         max(sum(o['threat_s'] is not None for o in out), 1), 3),
                'detect_latency_median_s': (round(st.median(lat), 2) if (lat := [o['detect_latency_s'] for o in out
                                            if o['detect_latency_s'] is not None]) else None),
            })
            print(rows[-1], flush=True)
    with open(os.path.join(RES, 'scenario_results.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({'params': params, 'N': N, 'horizon_s': HORIZON, 'rows': rows},
              open(os.path.join(RES, 'scenario_results.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
