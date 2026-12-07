# Discovering Predictive Features of Multiple Sclerosis from Clinically Isolated Syndrome with Machine Learning

[![AIH-2024](https://img.shields.io/badge/AIH-2024-blue)](https://doi.org/10.36922/aih.4255)
[![DOI](https://img.shields.io/badge/DOI-10.36922%2Faih.4255-informational)](https://doi.org/10.36922/aih.4255)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)](https://doi.org/10.17632/8wk5hjx7x2.1)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)](Pipfile)

Code, data splits, trained models and figures for predicting which patients with clinically isolated syndrome (CIS) convert to multiple sclerosis (MS), plus follow-up analyses added after publication.

<p align="center"><img src="figures/teaser/fig_teaser_v2.png" width="100%" alt="Four panels left to right. 1: 273 CIS patients with 20 first-visit variables, 125 of whom converted to MS. 2: six classifiers reach a nested cross-validation AUC near 0.90. 3: all six models rank periventricular lesions first by SHAP, with per-patient agreement rho 0.85. 4: missing the periventricular lesions loses up to 26% of converters."></p>

**Six classifiers trained on routine first-visit data predict conversion about equally well, and all rank periventricular lesions first, so missing those lesions costs converters.**
(1) 273 patients with clinically isolated syndrome, 125 of whom converted to MS; 20 variables from the first visit (MRI slice schematic). (2) CB CatBoost, XGB XGBoost, LGB LightGBM, RF random forest, SVM, LR logistic regression; AUC with tuning nested inside each training fold: dot mean over five outer folds, bar bootstrap 95% interval, dashed line AUC 0.90. (3) Rank of mean |SHAP| on held-out patients; ρ is the median Spearman correlation of single-patient SHAP values over the 15 model pairs. (4) Positive periventricular indicators set to absent at test time (threshold 0.5): share of converters no longer flagged; line mean, band range over the six models.

## Main findings

- **Periventricular lesions on the first MRI matter most.** All six models rank this indicator first. Infratentorial lesions, oligoclonal bands and years of schooling follow, so imaging, cerebrospinal fluid and demographic data each add to the prediction.
- **The choice of classifier matters little.** CatBoost leads in the paper's setup, but that setup tunes hyperparameters on the folds it reports. With tuning nested inside each training fold, all six models score about the same and their confidence intervals overlap.
- **MRI and clinical variables carry complementary information.** The four MRI lesion indicators alone and all other variables alone both predict clearly worse than the full set.
- **The models agree patient by patient, not only on average.** The SHAP explanations of single patients are strongly correlated across model families. The single most important feature for a given patient still often differs between models.
- **A missed periventricular lesion costs sensitivity.** If an automated segmentation misses the periventricular lesions, a model trained on clinical labels loses converters. Lowering the decision threshold recovers them only by flagging more non-converters; retraining on the noisy indicator cuts the loss by half or more.

| Model | AUC, paper setup | AUC, nested CV [95% CI] | MRI indicators only | Other variables only |
|---|---:|---:|---:|---:|
| CatBoost | **0.931** | 0.900 [0.863, 0.932] | 0.840 | 0.845 |
| XGBoost | 0.920 | **0.902** [0.862, 0.937] | 0.850 | 0.835 |
| LightGBM | 0.915 | 0.896 [0.857, 0.931] | 0.845 | 0.828 |
| Random Forest | 0.910 | **0.902** [0.865, 0.935] | 0.843 | 0.841 |
| SVM | 0.899 | 0.883 [0.842, 0.921] | 0.767 | 0.811 |
| Logistic Regression | 0.892 | 0.889 [0.850, 0.924] | 0.834 | 0.815 |

Paper setup: pooled out-of-fold predictions of all 273 patients, as in the article. Other columns: mean over the five outer folds, bootstrap 95% interval.

## Comparison with related work

Earlier studies train one or a few models and read the predictors from one explanation. They leave open whether the ranking holds across model families and what an error in the MRI indicator costs, which matters once that indicator comes from automated segmentation.

| Work | Cohort · patients | Models | Explanation | Compared across models | Tuning apart from test | MRI input errors |
|---|---|---:|---|:---:|:---:|:---:|
| [Rasouli et al. (2024)](https://doi.org/10.1016/j.msard.2024.105614) | Mexican · 273 | 1 | SHAP | ❌ | ✅ | ❌ |
| [Haouam & Benmalek (2024)](https://doi.org/10.54364/aaiml.2024.41116) | Mexican · 265 | 4 | Variable importance | ? | ? | ❌ |
| [Daniel et al. (2024)](https://doi.org/10.1101/2024.07.18.24310578) | Mexican + Lithuanian · 411 | 5 | Permutation importance | ? | ? | ❌ |
| [SeruNet-MS (2025)](https://doi.org/10.3390/neurolint17090151) | Mexican · 177 | 9 | SHAP, one model | ❌ | — | ❌ |
| [Ghazy et al. (2026)](https://doi.org/10.1038/s41598-026-63991-1) | Mexican · 273 | 1 | SHAP | ❌ | ✅ | ❌ |
| [Zhang et al. (2019)](https://doi.org/10.1016/j.nicl.2018.11.003) | Single centre · 84 | 1 | Feature importance | ❌ | ? | Partly |
| [Wottschel et al. (2015)](https://doi.org/10.1016/j.nicl.2014.11.021) | Single cohort · 74 | 1 | Feature selection | ❌ | ❌ | ❌ |
| **This work** | Mexican · 273 | 6 | SHAP, all models | ✅ | ✅ | ✅ |

✅ covered, ❌ not covered, ? not clear from the available text, — no tuning; Partly: manual vs automated segmentation swapped, error size not varied. The last two rows use image lesion features.

## Repository layout

| Folder | Contents |
|---|---|
| [`data/`](data/) | Raw dataset and fixed 5-fold splits |
| [`notebooks/`](notebooks/) | Paper pipeline: training, tests, SHAP |
| [`src/`](src/) | Preprocessing, training, metrics, plotting helpers |
| [`results/`](results/) | Trained models, predictions, SHAP values |
| [`scripts/`](scripts/) | Nested CV, ablation, bootstrap intervals |
| [`analyses_2026-11/`](analyses_2026-11/) | SHAP agreement, missed-indicator simulation |
| [`img/`](img/) | Figures of the paper and follow-ups |
| [`figures/teaser/`](figures/teaser/) | README teaser: TikZ source, PDF, PNG |

## Data

The study uses the public cohort of 273 newly diagnosed CIS patients from Mexico City (Pineda & Flores Rivera, [Mendeley Data](https://doi.org/10.17632/8wk5hjx7x2.1)). The repository includes it so the results reproduce exactly:

- `data/conversion_predictors_of_clinically_isolated_syndrome_to_multiple_sclerosis.csv`: raw data, CC BY 4.0.
- `data/train/`, `data/val/`: the stratified 5-fold splits used in the paper.

The target is conversion to clinically definite MS (1 = MS). `Initial_EDSS` and `Final_EDSS` are dropped; initial symptom and mono/polysymptomatic onset are one-hot encoded.

## Installation

```bash
git clone https://github.com/luumsk/CIStoCDMS.git && cd CIStoCDMS
pip install pipenv && pipenv install    # pinned versions in Pipfile.lock; needs Python 3.10–3.12
pipenv shell
```

## Reproducing the results

Trained models and predictions are already in `results/`, so steps 1 and 4 can be skipped. Run notebooks from `notebooks/` and scripts from the repository root.

```bash
# 1. Tune and train the six models (paper setup); saves to results/<model>/
#    notebooks/CB, XGBoost, LGBM, RF, SVM, LR.ipynb
# 2. Metrics, statistical tests and SHAP figures of the paper
#    notebooks/predict.ipynb, statistical_test.ipynb, explain.ipynb
# 3. Bootstrap 95% intervals for the paper-setup AUC
python scripts/auc_bootstrap.py
# 4. Nested cross-validation, all variables and the feature ablation (per model)
python scripts/nested_cv.py catboost              # catboost | xgboost | lgbm | rf | svm | lr
python scripts/nested_cv.py catboost 100 4 mri    # also: nonmri
python scripts/nested_cv_summary.py               # add --ablation for the subset table
# 5. SHAP of the nested-CV models and patient-level agreement
python scripts/nested_shap.py
python analyses_2026-11/scripts/shap_agreement.py
# 6. Missed periventricular indicator: simulation, threshold re-tuning, noisy training, figure
python analyses_2026-11/scripts/indicator_error_simulation.py
python analyses_2026-11/scripts/indicator_threshold_check.py
python analyses_2026-11/scripts/indicator_noisy_training.py
python analyses_2026-11/scripts/plot_indicator_error.py
```

| Result | Script | Output file |
|---|---|---|
| Metrics table (paper) | `notebooks/predict.ipynb` | notebook output |
| Friedman/Nemenyi test, CD diagram (paper) | `notebooks/statistical_test.ipynb` | `img/critical_difference_plot.jpeg` |
| SHAP heatmap, ranking, interactions (paper) | `notebooks/explain.ipynb` | `img/feature_importance_heatmap.jpeg`, `img/feature_ranking.jpeg`, `img/pair_*.jpeg` |
| ROC curves, confusion matrices (paper) | `notebooks/explain.ipynb` | `img/roc_curves.jpeg`, `img/confusion_matrices.jpeg` |
| Nested CV and ablation AUC | `scripts/nested_cv_summary.py` | `results/nested_cv/<model>[_mri\|_nonmri].json` |
| Nested-CV SHAP ranking | `scripts/nested_shap.py` | `img/nested_shap_global_ranking.jpeg`, `img/nested_shap_by_models.jpeg` |
| Patient-level SHAP agreement | `analyses_2026-11/scripts/shap_agreement.py` | `analyses_2026-11/results/shap_agreement_*` |
| Missed-indicator simulation | `analyses_2026-11/scripts/indicator_error_simulation.py` | `analyses_2026-11/results/indicator_error_simulation.{csv,png,pdf}` |
| Threshold re-tuning, false positives | `analyses_2026-11/scripts/indicator_threshold_check.py` | `analyses_2026-11/results/indicator_threshold_check.csv` |
| Training on noisy indicators | `analyses_2026-11/scripts/indicator_noisy_training.py` | `analyses_2026-11/results/indicator_noisy_training.csv` |
| Teaser figure (TikZ, numbers from the rows above) | `figures/teaser/fig_teaser_v2.tex` | `figures/teaser/fig_teaser_v2.{pdf,png}` |

## Citation

M. S. K. Luu, B. N. Tuchinov, A. I. Prokaeva, D. S. Korobko, N. A. Malkova, A. A. Tulupov. Discovering predictive features of multiple sclerosis from clinically isolated syndrome with machine learning. *Artificial Intelligence in Health*, 1(4):107–122, 2024. [doi:10.36922/aih.4255](https://doi.org/10.36922/aih.4255)

```bibtex
@article{luu2024discovering,
  title   = {Discovering predictive features of multiple sclerosis from clinically isolated syndrome with machine learning},
  author  = {Luu, Minh Sao Khue and Tuchinov, Bair N. and Prokaeva, Anna I. and Korobko, Denis S. and Malkova, Nadezhda A. and Tulupov, Andrey A.},
  journal = {Artificial Intelligence in Health},
  volume  = {1},
  number  = {4},
  pages   = {107--122},
  year    = {2024},
  doi     = {10.36922/aih.4255}
}
```

GitHub reads the same reference from [`CITATION.cff`](CITATION.cff). If you use the data, also cite its source:

```bibtex
@misc{pineda_cis_ms_dataset,
  title     = {Conversion predictors of Clinically Isolated Syndrome to Multiple Sclerosis in Mexican patients: a prospective study},
  author    = {Pineda, Benjamin and Flores Rivera, Jose De Jesus},
  publisher = {Mendeley Data},
  version   = {1},
  doi       = {10.17632/8wk5hjx7x2.1}
}
```

## License

Code: [MIT](LICENSE). The dataset keeps its [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license from its authors. The models are for research only and are not validated for clinical use.

Work done at the Stream Data Analytics and Machine Learning Laboratory, Novosibirsk State University, with the International Tomography Center SB RAS and the State Novosibirsk Regional Clinical Hospital.
