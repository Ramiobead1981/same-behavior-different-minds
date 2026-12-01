"""Figures for the revised paper, generated only from results/*.json and results/*.csv."""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9})


def fig_architecture():
    """Fig. 1: the model structure (memories, production systems, environment actors)."""
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.axis('off')

    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec='black', lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.0)

    box(0.02, 0.55, 0.30, 0.38, 'Pedestrian agent (x group size)\nprocedural productions\n'
        'look / use_phone / cross_* / wait /\nfollow / ignore / abort /\ncontinue / median / finish', '#dbe9f6')
    box(0.02, 0.08, 0.30, 0.36, 'Working memory (per agent)\ngoal | percept | attention |\nhearing | self', '#eef5fb')
    box(0.37, 0.55, 0.26, 0.38, 'Perceptual modules\nvision: 200 ms delayed action\n'
        'auditory: separate system\n(replaced with headphones)', '#e7f3e7')
    box(0.68, 0.55, 0.30, 0.38, 'Environment actor: traffic\nnew gap every 1.5 s\n'
        'yield prob. crosswalk / mid-block', '#fbe9d7')
    box(0.68, 0.08, 0.30, 0.36, 'Environment memory\nroad: crosswalk, lanes,\ngap, threat', '#fdf3e8')
    box(0.38, 0.08, 0.24, 0.36, 'Scenario = initial conditions\ncrosswalk, lanes, arrival,\n'
        'group size, attention,\nhearing, mobility', '#f2f2f2')
    for (x1, y1, x2, y2) in [(0.17, 0.55, 0.17, 0.44), (0.32, 0.74, 0.38, 0.74), (0.62, 0.74, 0.68, 0.74),
                             (0.83, 0.55, 0.83, 0.44), (0.62, 0.26, 0.68, 0.26), (0.38, 0.26, 0.32, 0.26)]:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax.text(0.5, 0.99, 'One procedural rule set, 50 ms match-select-fire cycle, noisy utility selection (epiNgen5)',
            ha='center', va='top', fontsize=8, style='italic')
    fig.savefig(os.path.join(FIG, 'fig1_architecture.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def fig_roc_calibration():
    """Fig. 2: held-out ROC and per-context calibration on JAAD."""
    rows = list(csv.DictReader(open(os.path.join(RES, 'jaad_predictions.csv'))))
    y = np.array([int(r['y']) for r in rows])
    val = json.load(open(os.path.join(RES, 'jaad_validation.json')))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8))
    keys = {'p_model': 'model', 'p_logreg': 'logistic_regression', 'p_crosswalk': 'crosswalk_only'}
    for col, lab, ls in (('p_model', 'Production-system model', '-'), ('p_logreg', 'Logistic regression', '--'),
                         ('p_crosswalk', 'Crosswalk only', '-.')):
        p = np.array([float(r[col]) for r in rows])
        fpr, tpr, _ = roc_curve(y, p)
        key = keys[col]
        a1.plot(fpr, tpr, ls, label=f"{lab} (AUC {val[key]['AUC']:.2f})")
    a1.plot([0, 1], [0, 1], ':', color='grey', label='Base rate (AUC 0.50)')
    a1.set_xlabel('False positive rate'); a1.set_ylabel('True positive rate')
    a1.legend(fontsize=6.5, loc='lower right'); a1.set_title('(a) Held-out ROC, JAAD', fontsize=9)
    cells = val['cells']
    obs = [c['observed'] for c in cells.values()]
    mod = [c['model'] for c in cells.values()]
    n = [c['n'] for c in cells.values()]
    a2.scatter(mod, obs, s=[max(8, k) for k in n], alpha=0.6, edgecolor='black', lw=0.5)
    a2.plot([0, 1], [0, 1], ':', color='grey')
    a2.set_xlim(0, 1.02); a2.set_ylim(0, 1.02)
    a2.set_xlabel('Model: predicted P(cross)'); a2.set_ylabel('Observed crossing rate')
    a2.set_title('(b) Calibration by context cell', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig2_jaad_validation.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def fig_scenarios():
    """Fig. 3: crossing-onset distributions per scenario (same model, different initial conditions)."""
    sc = json.load(open(os.path.join(RES, 'scenario_results.json')))['rows']
    names = [r['scenario'] for r in sc]
    med = [r['onset_median_s'] or 0 for r in sc]
    q1 = [r['onset_q1_s'] or 0 for r in sc]
    q3 = [r['onset_q3_s'] or 0 for r in sc]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    yy = np.arange(len(names))[::-1]
    ax.hlines(yy, q1, q3, lw=4, color='#9ecae1')
    ax.plot(med, yy, 'o', color='#08519c', ms=4)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel('Crossing onset after arriving at the curb (s): median and interquartile range')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig3_scenarios.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig_architecture()
    fig_roc_calibration()
    fig_scenarios()
    print('figures ->', os.path.abspath(FIG))
