"""
Does the cue the model points to (looking toward traffic) add information beyond the context inputs?

The model's crossing decision is gated by a look: a pedestrian crosses only after a look production has
written the gap into the percept buffer (or by following a group member). Table 7 therefore lists head
orientation as the observable stand-in for this internal state. JAAD annotates per frame whether the
pedestrian is looking toward the ego-vehicle ('look' = looking), which is that cue.

Leak control: the cue is read ONLY from frames at least 1 s (30 frames) before the decision point, the
same window as the context inputs used in validate_jaad.py. Same 243 pedestrians, same grouped folds.

Compared on held-out predictions:
    context LR            logistic regression on the 4 context inputs (as in the paper)
    context + look LR     the same plus the pre-decision looking cue
    model                 held-out P(cross) of the production-system model (results/jaad_predictions.csv)
    model + look          logistic stacking of logit(model P) and the looking cue, fitted on training folds
Bootstrap CIs resample videos (2,000 resamples).
"""
import csv
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
JAAD = os.environ.get('JAAD_PATH') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'JAAD')   # clone of github.com/ykotseruba/JAAD

def _sub(root, *names):
    """Annotation folder: official JAAD repo name first, then older local copies."""
    for n in names:
        if os.path.isdir(os.path.join(root, n)):
            return n
    return names[0]

PRE_GAP_FRAMES = 30
FOLDS = 5
B = 2000

sys.path.insert(0, HERE)
import validate_jaad as vj  # noqa: E402

vj.DATA = os.path.join(RES, 'jaad_pedestrians.csv')


def pre_decision_looking():
    """id -> (any look in pre window, fraction of pre-window frames looking)."""
    dp = {}
    for f in glob.glob(os.path.join(JAAD, _sub(JAAD, 'annotations_attributes', 'JAAD_attributes'), '*.xml')):
        for p in ET.parse(f).getroot():
            if p.get('decision_point', '-1') != '-1':
                dp[p.get('id')] = int(p.get('decision_point'))
    out = {}
    for f in glob.glob(os.path.join(JAAD, _sub(JAAD, 'annotations', 'JAAD_annotations'), '*.xml')):
        for tr in ET.parse(f).getroot().iter('track'):
            if tr.get('label') != 'pedestrian':
                continue
            pid, looks = None, []
            for box in tr.iter('box'):
                if box.get('outside') == '1':
                    continue
                a = {x.get('name'): x.text for x in box.iter('attribute')}
                pid = a.get('id', pid)
                looks.append((int(box.get('frame')), a.get('look') == 'looking'))
            if pid in dp:
                pre = [l for fr, l in looks if fr <= dp[pid] - PRE_GAP_FRAMES]
                if pre:
                    prev = out.get(pid, (0, []))
                    out[pid] = (int(prev[0] or any(pre)), prev[1] + pre)
    return {k: (v[0], float(np.mean(v[1])), len(v[1])) for k, v in out.items()}


def boot_diff(y, a, b, videos, rng):
    vids = np.array(sorted(set(videos)))
    idx = {v: np.where(np.array(videos) == v)[0] for v in vids}
    d = []
    for _ in range(B):
        s = np.concatenate([idx[v] for v in rng.choice(vids, len(vids))])
        if len(set(y[s])) < 2:
            continue
        d.append(roc_auc_score(y[s], b[s]) - roc_auc_score(y[s], a[s]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    peds = vj.load()
    look = pre_decision_looking()
    preds = {r['id']: float(r['p_model']) for r in csv.DictReader(open(os.path.join(RES, 'jaad_predictions.csv')))}
    peds = [p for p in peds if p['id'] in look and p['id'] in preds]
    y = np.array([p['y'] for p in peds])
    videos = [p['video'] for p in peds]
    X = vj.features(peds)
    L = np.array([[look[p['id']][0]] for p in peds], dtype=float)
    pm_ = np.clip(np.array([preds[p['id']] for p in peds]), 1e-3, 1 - 1e-3)
    logit = np.log(pm_ / (1 - pm_))[:, None]

    p_ctx, p_ctxL, p_mL = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=FOLDS).split(X, y, videos):
        p_ctx[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        XL = np.hstack([X, L])
        p_ctxL[te] = LogisticRegression(max_iter=1000).fit(XL[tr], y[tr]).predict_proba(XL[te])[:, 1]
        ML = np.hstack([logit, L])
        p_mL[te] = LogisticRegression(max_iter=1000).fit(ML[tr], y[tr]).predict_proba(ML[te])[:, 1]

    rng = np.random.default_rng(2027)
    looked = L[:, 0] == 1
    cw = X[:, 0] == 1
    res = {
        'n': int(len(y)), 'n_looked': int(looked.sum()),
        'p_cross_looked': float(y[looked].mean()), 'p_cross_not_looked': float(y[~looked].mean()),
        'n_cross_looked': int(y[looked].sum()), 'n_cross_not_looked': int(y[~looked].sum()),
        'by_crosswalk': {
            name: {'n_looked': int((looked & m).sum()), 'p_cross_looked': float(y[looked & m].mean()),
                   'n_not': int((~looked & m).sum()), 'p_cross_not': float(y[~looked & m].mean())}
            for name, m in (('crosswalk', cw), ('no_crosswalk', ~cw))},
        'auc': {'context_lr': roc_auc_score(y, p_ctx), 'context_look_lr': roc_auc_score(y, p_ctxL),
                'model': roc_auc_score(y, pm_), 'model_look': roc_auc_score(y, p_mL)},
        'brier': {'context_lr': brier_score_loss(y, p_ctx), 'context_look_lr': brier_score_loss(y, p_ctxL),
                  'model': brier_score_loss(y, pm_), 'model_look': brier_score_loss(y, p_mL)},
        'ci_auc_gain_context': boot_diff(y, p_ctx, p_ctxL, videos, rng),
        'ci_auc_gain_model': boot_diff(y, pm_, p_mL, videos, rng),
    }
    # window-length control: pedestrians observed longer have more chances to be seen looking,
    # and window length itself differs by outcome
    nwin = np.array([look[p['id']][2] for p in peds], dtype=float)
    tert = np.quantile(nwin, [1 / 3, 2 / 3])
    bins = np.digitize(nwin, tert)
    res['window_frames_median'] = {'crossers': float(np.median(nwin[y == 1])),
                                   'non_crossers': float(np.median(nwin[y == 0])),
                                   'looked': float(np.median(nwin[looked])), 'not_looked': float(np.median(nwin[~looked]))}
    res['by_window_tertile'] = [{'n_looked': int((looked & (bins == b)).sum()),
                                 'p_cross_looked': float(y[looked & (bins == b)].mean()),
                                 'n_not': int((~looked & (bins == b)).sum()),
                                 'p_cross_not': float(y[~looked & (bins == b)].mean())} for b in range(3)]
    Z = np.column_stack([L[:, 0], np.log(nwin), X])
    coef = LogisticRegression(C=1e6, max_iter=5000).fit(Z, y).coef_[0][0]
    vids = np.array(sorted(set(videos)))
    vidx = {v: np.where(np.array(videos) == v)[0] for v in vids}
    diffs, coefs = [], []
    for _ in range(B):
        s = np.concatenate([vidx[v] for v in rng.choice(vids, len(vids))])
        lk, yy = L[s, 0] == 1, y[s]
        if lk.all() or (~lk).all() or len(set(yy)) < 2:
            continue
        diffs.append(yy[lk].mean() - yy[~lk].mean())
        coefs.append(LogisticRegression(C=1e6, max_iter=5000).fit(Z[s], yy).coef_[0][0])
    res['diff_looked_minus_not'] = float(y[looked].mean() - y[~looked].mean())
    res['ci_diff'] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    res['adj_look_coef'] = float(coef)
    res['ci_adj_look_coef'] = [float(np.percentile(coefs, 2.5)), float(np.percentile(coefs, 97.5))]
    json.dump(res, open(os.path.join(RES, 'looking_cue.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
