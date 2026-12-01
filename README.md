# Same Behavior, Different Minds

Code and results for the paper:

> R. Obead and C. Joslin, "Same Behavior, Different Minds: A Production-System Model of Pedestrian
> Crossing Decisions for Autonomous Vehicles," in *Intelligent Systems and Applications (IntelliSys 2027)*,
> Lecture Notes in Networks and Systems, Springer, to appear.

The model is a production system built in the [epiNgen5](https://github.com/rlwest/epiNgen5)
architecture. One procedural rule set, running on a 50 ms match–select–fire cycle with noisy
utility-based conflict resolution, covers seven pedestrian crossing behaviors (rolling, no crosswalk,
multi-stage, group, hesitant/aborted, phone, headphones). The categories differ only in initial
conditions; group members are separate agents and traffic is an environment process.

## Contents

| Folder | What it contains |
|---|---|
| `code/pedestrian_model.py` | The model: productions, agents, traffic, and `simulate()` |
| `code/extract_jaad.py` | Builds `results/jaad_pedestrians.csv` from the JAAD annotations |
| `code/validate_jaad.py` | Held-out test on 243 JAAD pedestrians (5-fold CV grouped by video) and baselines |
| `code/stats.py` | Bootstrap confidence intervals for the held-out comparison |
| `code/sensitivity.py` | One-at-a-time sensitivity analysis of the 15 values fixed a priori |
| `code/scenario_experiments.py` | Scenario simulations (Section 6 of the paper) |
| `code/looking_cue.py` | Check of the looking-toward-vehicle cue on JAAD |
| `code/make_figures.py` | Figures 2 and 3 of the paper |
| `results/` | All numbers reported in the paper (CSV, JSON, and run logs) |
| `figures/` | Figures as used in the paper |

## Setup

Python 3 with `numpy`, `scikit-learn`, and `matplotlib`:

```
pip install -r requirements.txt
```

Clone epiNgen5 and JAAD next to this repository (or set `EPINGEN5_PATH` and `JAAD_PATH` to their folders):

```
git clone https://github.com/rlwest/epiNgen5.git
git clone https://github.com/ykotseruba/JAAD.git
```

The code was tested with epiNgen5 commit `3450edf`. It uses the architecture without modification.
Only the JAAD annotation XML files are needed (`annotations/` and `annotations_attributes/`), not the video clips.

## Running

From the repository folder:

```
python code/extract_jaad.py          # JAAD annotations -> results/jaad_pedestrians.csv
python code/validate_jaad.py         # held-out test -> results/jaad_validation.json, jaad_predictions.csv
python code/stats.py                 # bootstrap intervals -> results/jaad_bootstrap.json
python code/scenario_experiments.py  # scenarios -> results/scenario_results.json, .csv
python code/sensitivity.py           # sensitivity -> results/sensitivity.json, .csv
python code/looking_cue.py           # looking cue -> results/looking_cue.json
python code/make_figures.py          # figures/
```

The model is stochastic, so a rerun gives values close to, but not always identical with, those in `results/`.

## Data

JAAD is described in A. Rasouli, I. Kotseruba, and J. K. Tsotsos, "Are they going to cross? A benchmark
dataset and baseline for pedestrian crosswalk behavior," ICCV Workshops, 2017. Its annotations are
released under the MIT License. `results/jaad_pedestrians.csv` contains per-pedestrian attributes
extracted from those annotations.

## License

MIT License (see `LICENSE`).
