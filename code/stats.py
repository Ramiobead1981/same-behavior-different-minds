"""Bootstrap 95% CIs (resampling videos) for held-out metrics, and parameter stability across folds."""
import csv
import json
import os
import statistics as st

import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
B = 2000


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, 'jaad_predictions.csv'))))
    videos = sorted({r['video'] for r in rows})
    by_video = {v: [r for r in rows if r['video'] == v] for v in videos}
    rng = np.random.default_rng(2027)
    cols = ['p_model', 'p_logreg', 'p_crosswalk', 'p_base']
    boot = {c: {'AUC': [], 'Brier': []} for c in cols}
    diff_auc, diff_brier, diff_auc_cw = [], [], []
    for _ in range(B):
        sample = [r for v in rng.choice(videos, len(videos)) for r in by_video[v]]
        y = np.array([int(r['y']) for r in sample])
        if y.min() == y.max():
            continue
        m = {}
        for c in cols:
            p = np.array([float(r[c]) for r in sample])
            m[c] = (roc_auc_score(y, p) if c != 'p_base' else 0.5, brier_score_loss(y, p))
            boot[c]['AUC'].append(m[c][0]); boot[c]['Brier'].append(m[c][1])
        diff_auc.append(m['p_model'][0] - m['p_logreg'][0])
        diff_brier.append(m['p_model'][1] - m['p_logreg'][1])
        diff_auc_cw.append(m['p_model'][0] - m['p_crosswalk'][0])

    def ci(xs):
        return [round(float(np.percentile(xs, 2.5)), 3), round(float(np.percentile(xs, 97.5)), 3)]

    out = {c: {k: ci(v) for k, v in d.items()} for c, d in boot.items()}
    out['model_minus_logreg'] = {'AUC': ci(diff_auc), 'Brier': ci(diff_brier)}
    out['model_minus_crosswalk_only'] = {'AUC': ci(diff_auc_cw)}
    val = json.load(open(os.path.join(RES, 'jaad_validation.json')))
    keys = [k for k in val['fold_params'][0] if k != 'train_logloss']
    out['param_stability'] = {k: {'mean': round(st.mean(f[k] for f in val['fold_params']), 2),
                                  'sd': round(st.stdev(f[k] for f in val['fold_params']), 2)} for k in keys}
    json.dump(out, open(os.path.join(RES, 'jaad_bootstrap.json'), 'w'), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
