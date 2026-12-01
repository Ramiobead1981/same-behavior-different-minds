"""
One-at-a-time sensitivity analysis of the values fixed a priori (Table 3).

Fifteen fixed values are each set to a lower and a higher setting (listed in VARIATIONS) while everything else stays at its default. For every setting:

  1. JAAD: held-out AUC and Brier on the 243 pedestrians, keeping each fold's fitted utilities
     (no refitting: this shows how much the held-out predictions depend on the value, not what a refit would give).
  2. Scenarios: the qualitative claims of Section 6 are re-checked with 1,000 runs per scenario.

Outputs: results/sensitivity.json and sensitivity.csv
"""
import csv
import json
import os
import random
import statistics as st
import sys
from multiprocessing import Pool

import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
sys.path.insert(0, HERE)
import pedestrian_model as pm  # noqa: E402
import validate_jaad as vj  # noqa: E402

vj.DATA = os.path.join(RES, 'jaad_pedestrians.csv')
R_JAAD = 30
N_SCEN = 1000
HORIZON = 10.0

# (name, kind, default, low, high); kind 'param' -> params dict, 'const' -> module constant
VARIATIONS = [
    ('GAP_PENALTY', 'param', 4.0, 2.0, 6.0),
    ('U_look', 'param', 2.0, 1.0, 3.0),
    ('U_phone', 'param', 4.6, 3.6, 5.6),
    ('U_abort', 'param', 0.5, 0.25, 0.75),
    ('U_continue', 'param', 1.0, 0.5, 1.5),
    ('NOISE', 'param', 1.0, 0.5, 1.5),
    ('P_gap_large', 'param', 0.5, 0.25, 0.75),
    ('P_yield_cw', 'param', 0.9, 0.8, 0.95),
    ('P_yield_mb', 'param', 0.6, 0.4, 0.8),
    ('VISION_CYCLES', 'const', 4, 2, 6),
    ('HEARING_CYCLES', 'const', 2, 1, 3),
    ('WAIT_CYCLES', 'const', 20, 10, 30),
    ('TRAFFIC_CYCLES', 'const', 30, 15, 45),
    ('CROSS_HALF_CYCLES', 'const', 40, 20, 60),
    ('GLANCE_P', 'const', 0.25, 0.125, 0.5),
]
CONST_DEFAULTS = {v[0]: v[2] for v in VARIATIONS if v[1] == 'const'}

BASE = {'crosswalk': 'yes', 'arrival': 'standing', 'group_size': 1, 'lanes': 'narrow',
        'attention': 'road', 'hearing': 'on', 'mobility': 'walk'}
SCEN = {
    'baseline': {}, 'phone': {'attention': 'phone'}, 'headphones': {'hearing': 'off'},
    'no_crosswalk': {'crosswalk': 'no'}, 'group_no_crosswalk': {'group_size': 3, 'crosswalk': 'no'},
    'rolling': {'mobility': 'roll'},
}


def _apply(setting):
    """setting: None or (name, kind, value). Sets module constants in this process; returns param overrides."""
    for k, v in CONST_DEFAULTS.items():
        setattr(pm, k, v)
    if setting is None:
        return {}
    name, kind, value = setting
    if kind == 'const':
        setattr(pm, name, value)
        return {}
    return {name: value}


def _jaad_one(args):
    ped, fitted, setting, seed = args
    over = _apply(setting)
    random.seed(seed)
    scen = {k: ped[k] for k in ('crosswalk', 'arrival', 'group_size', 'lanes')}
    params = {**fitted, **over}
    hits = sum(pm.simulate(scen, params, horizon_s=ped['horizon'])['crossed'] for _ in range(R_JAAD))
    return (hits + 0.5) / (R_JAAD + 1.0)


def _scen_one(args):
    scen, params, setting, seed = args
    over = _apply(setting)
    random.seed(seed)
    return pm.simulate(scen, {**params, **over}, horizon_s=HORIZON)


def summarize(out):
    crossed = [o for o in out if o['crossed']]
    onsets = [o['onset_s'] for o in crossed]
    threats = [o for o in out if o['threat_s'] is not None]
    return {
        'p_cross': len(crossed) / len(out),
        'onset_median': st.median(onsets) if onsets else None,
        'p_abort': sum(o['aborts'] > 0 for o in out) / len(out),
        'p_threat': len(threats) / len(out),
        'p_never_noticed': (sum(o['detect_latency_s'] is None for o in threats) / len(threats)) if threats else 0.0,
        'p_followed': sum(o['followed'] for o in crossed) / max(len(crossed), 1),
    }


def claims(s):
    b, ph, hp, nc, gnc, rl = (s[k] for k in ('baseline', 'phone', 'headphones', 'no_crosswalk',
                                             'group_no_crosswalk', 'rolling'))
    return {
        'phone_delays_onset': ph['onset_median'] - b['onset_median'] >= 0.5,
        'headphones_onset_unchanged': abs(hp['onset_median'] - b['onset_median']) <= 0.25,
        'headphones_more_unnoticed': hp['p_never_noticed'] > b['p_never_noticed'],
        'dissociation': (ph['onset_median'] - b['onset_median'] > hp['onset_median'] - b['onset_median'])
                        and (hp['p_never_noticed'] > ph['p_never_noticed']),
        'group_raises_crossing_no_cw': gnc['p_cross'] > nc['p_cross'] and gnc['p_followed'] > 0,
        'more_aborts_no_cw': nc['p_abort'] > b['p_abort'],
        'rolling_less_exposure': rl['p_threat'] < b['p_threat'],
    }


def main():
    peds = vj.load()
    y = np.array([p['y'] for p in peds])
    videos = [p['video'] for p in peds]
    X = vj.features(peds)
    val = json.load(open(os.path.join(RES, 'jaad_validation.json')))
    folds = [{k: v for k, v in fp.items() if k != 'train_logloss'} for fp in val['fold_params']]
    fold_of = np.zeros(len(peds), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(X, y, videos)):
        fold_of[te] = k
    mean_params = {k: st.mean(f[k] for f in folds) for k in folds[0]}

    settings = [('default', None)]
    for name, kind, d, lo, hi in VARIATIONS:
        settings += [(f'{name}={lo}', (name, kind, lo)), (f'{name}={hi}', (name, kind, hi))]

    rows = []
    with Pool() as pool:
        for label, setting in settings:
            p = np.array(pool.map(_jaad_one, [(ped, folds[fold_of[i]], setting, 300000 + i)
                                              for i, ped in enumerate(peds)], chunksize=8))
            sc = {}
            for sname, delta in SCEN.items():
                out = pool.map(_scen_one, [({**BASE, **delta}, mean_params, setting, 7_000_000 + i)
                                           for i in range(N_SCEN)], chunksize=50)
                sc[sname] = summarize(out)
            row = {'setting': label, 'auc': roc_auc_score(y, p), 'brier': brier_score_loss(y, p),
                   **claims(sc), 'scenarios': sc}
            rows.append(row)
            print(label, round(row['auc'], 3), round(row['brier'], 3),
                  {k: v for k, v in row.items() if isinstance(v, bool)}, flush=True)

    flags = [k for k, v in rows[0].items() if isinstance(v, bool)]
    var = rows[1:]
    summary = {
        'n_settings': len(var),
        'auc_default': rows[0]['auc'], 'auc_min': min(r['auc'] for r in var), 'auc_max': max(r['auc'] for r in var),
        'brier_min': min(r['brier'] for r in var), 'brier_max': max(r['brier'] for r in var),
        'claims_held': {f: sum(r[f] for r in var) for f in flags},
        'claims_failed_in': {f: [r['setting'] for r in var if not r[f]] for f in flags},
    }
    json.dump({'summary': summary, 'rows': rows}, open(os.path.join(RES, 'sensitivity.json'), 'w'), indent=2,
              default=float)
    with open(os.path.join(RES, 'sensitivity.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['setting', 'auc', 'brier'] + flags)
        for r in rows:
            w.writerow([r['setting'], f"{r['auc']:.3f}", f"{r['brier']:.3f}"] + [int(r[f]) for f in flags])
    print(json.dumps(summary, indent=2, default=float))


if __name__ == '__main__':
    main()
