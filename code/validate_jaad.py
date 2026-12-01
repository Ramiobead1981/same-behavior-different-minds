"""
Held-out test of the unified epiNgen5 pedestrian model on JAAD crossing decisions.

Evaluation set: JAAD pedestrians with a real crossing outcome (crossing = 1 or 0; -1 = "irrelevant")
that have an annotated decision point and at least one annotated frame 1 s or more before it, and who
have not started crossing by then. Each pedestrian becomes a scenario built only from information
available 1 s before the decision point:
    crosswalk  <- designated (D/ND)
    arrival    <- walking/standing in the last frame at least 1 s before the decision point
    group_size <- group_size
    lanes      <- num_lanes >= 4 -> wide
The horizon is the SAME for every pedestrian (HORIZON_S). An earlier version used the time each
pedestrian stayed in view, which leaks the label (non-crossers leave the frame sooner).
The model is run R times per pedestrian; P(cross) is the fraction of runs in which the focal agent
starts crossing within the horizon.

Protocol: 5-fold cross-validation grouped by video (no video appears in both train and test).
Three utilities are estimated on the training folds by random search on log-loss; everything else
(timing, noise, phone and hearing parameters) is fixed a priori. Baselines on the same folds:
base rate, and logistic regression on the same inputs.
"""
import csv
import json
import math
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
import pedestrian_model as pm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'results', 'jaad_pedestrians.csv')
OUT = os.path.join(HERE, '..', 'results')
FREE = ['U_cross', 'B_crosswalk', 'U_keep_walking']
BOUNDS = {'U_cross': (-4, 4), 'B_crosswalk': (-2, 6), 'U_keep_walking': (-2, 6)}
N_CANDIDATES = 40
R_FIT, R_TEST = 20, 60
FOLDS = 5
SEED = 2027
HORIZON_S = 4.0   # every JAAD crosser starts within 3.3 s of the decision point; features are read 1 s before it


def load():
    rows = []
    for x in csv.DictReader(open(DATA)):
        if x['crossing'] not in ('0', '1'):
            continue
        if not x['decision_point'] or int(x['pre_frames']) == 0 or x['crossing_before_pre_end'] == '1':
            continue  # no pre-decision observation, or already crossing: nothing to predict
        rows.append({
            'video': x['video'], 'id': x['id'], 'y': int(x['crossing']),
            'crosswalk': 'yes' if x['designated'] == 'D' else 'no',
            'arrival': 'walking' if x['action_pre'] == 'walking' else 'standing',
            'group_size': int(x['group_size']),
            'lanes': 'wide' if int(x['num_lanes']) >= 4 else 'narrow',
            'horizon': HORIZON_S,
        })
    return rows


def _p_cross(args):
    ped, params, R, seed = args
    random.seed(seed)
    scen = {k: ped[k] for k in ('crosswalk', 'arrival', 'group_size', 'lanes')}
    hits = sum(pm.simulate(scen, params, horizon_s=ped['horizon'])['crossed'] for _ in range(R))
    return (hits + 0.5) / (R + 1.0)  # smoothed so log-loss is finite


def predict(pool, peds, params, R, seed):
    return np.array(pool.map(_p_cross, [(p, params, R, seed + i) for i, p in enumerate(peds)], chunksize=8))


def fit(pool, train, rng):
    y = np.array([p['y'] for p in train])
    best, best_loss = None, math.inf
    cands = [{k: pm.DEFAULT_PARAMS[k] for k in FREE}]
    cands += [{k: rng.uniform(*BOUNDS[k]) for k in FREE} for _ in range(N_CANDIDATES)]
    for i, c in enumerate(cands):
        loss = log_loss(y, predict(pool, train, c, R_FIT, 1000 * i), labels=[0, 1])
        if loss < best_loss:
            best, best_loss = c, loss
    # local refinement around the best candidate
    for j in range(20):
        c = {k: min(max(best[k] + rng.gauss(0, 0.5), BOUNDS[k][0]), BOUNDS[k][1]) for k in FREE}
        loss = log_loss(y, predict(pool, train, c, R_FIT, 50000 + 1000 * j), labels=[0, 1])
        if loss < best_loss:
            best, best_loss = c, loss
    return best, best_loss


def features(peds):
    return np.array([[p['crosswalk'] == 'yes', p['arrival'] == 'walking', min(p['group_size'], 4),
                      p['lanes'] == 'wide'] for p in peds], dtype=float)


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    tpr = ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
    tnr = ((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
    return {'AUC': roc_auc_score(y, p), 'Brier': brier_score_loss(y, p),
            'LogLoss': log_loss(y, np.clip(p, 1e-3, 1 - 1e-3), labels=[0, 1]),
            'Accuracy': (pred == y).mean(), 'BalancedAcc': (tpr + tnr) / 2}


def main():
    peds = load()
    y = np.array([p['y'] for p in peds])
    groups = [p['video'] for p in peds]
    print(f'{len(peds)} pedestrians, {y.sum()} crossed, {len(set(groups))} videos')
    rng = random.Random(SEED)
    p_model, p_lr, p_base = np.zeros(len(peds)), np.zeros(len(peds)), np.zeros(len(peds))
    p_cw = np.zeros(len(peds))
    fold_params = []
    X = features(peds)
    with Pool() as pool:
        for k, (tr, te) in enumerate(GroupKFold(n_splits=FOLDS).split(X, y, groups)):
            train = [peds[i] for i in tr]
            test = [peds[i] for i in te]
            params, loss = fit(pool, train, rng)
            fold_params.append({**params, 'train_logloss': loss})
            p_model[te] = predict(pool, test, params, R_TEST, 900000 + 1000 * k)
            lr = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
            p_lr[te] = lr.predict_proba(X[te])[:, 1]
            p_base[te] = y[tr].mean()
            cw = LogisticRegression(max_iter=1000).fit(X[tr][:, :1], y[tr])
            p_cw[te] = cw.predict_proba(X[te][:, :1])[:, 1]
            print(f'fold {k}: train logloss {loss:.3f}  params ' +
                  ', '.join(f'{a}={b:.2f}' for a, b in params.items()), flush=True)

    res = {'n': len(peds), 'n_crossed': int(y.sum()),
           'model': metrics(y, p_model), 'logistic_regression': metrics(y, p_lr), 'base_rate': metrics(y, p_base),
           'crosswalk_only': metrics(y, p_cw),
           'fold_params': fold_params}

    # calibration by context cell: observed vs. predicted crossing rate
    cells = {}
    for p, pm_, pl in zip(peds, p_model, p_lr):
        key = f"cw={p['crosswalk']}|{p['arrival']}|{'group' if p['group_size'] > 1 else 'alone'}"
        c = cells.setdefault(key, {'n': 0, 'obs': 0, 'model': 0.0, 'lr': 0.0})
        c['n'] += 1; c['obs'] += p['y']; c['model'] += pm_; c['lr'] += pl
    res['cells'] = {k: {'n': v['n'], 'observed': v['obs'] / v['n'], 'model': v['model'] / v['n'],
                        'logreg': v['lr'] / v['n']} for k, v in sorted(cells.items())}
    with open(os.path.join(OUT, 'jaad_validation.json'), 'w') as fh:
        json.dump(res, fh, indent=2, default=float)
    with open(os.path.join(OUT, 'jaad_predictions.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['video', 'id', 'y', 'p_model', 'p_logreg', 'p_base', 'p_crosswalk'])
        for p, a, b, c, d in zip(peds, p_model, p_lr, p_base, p_cw):
            w.writerow([p['video'], p['id'], p['y'], f'{a:.4f}', f'{b:.4f}', f'{c:.4f}', f'{d:.4f}'])
    for name in ('model', 'logistic_regression', 'crosswalk_only', 'base_rate'):
        print(name, {k: round(v, 3) for k, v in res[name].items()})
    for k, v in res['cells'].items():
        print(f"{k:32s} n={v['n']:3d} obs={v['observed']:.2f} model={v['model']:.2f} lr={v['logreg']:.2f}")


if __name__ == '__main__':
    main()
