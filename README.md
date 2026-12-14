# Reliability of Machine Learning Classifiers under Distribution Shift in Particle Physics

**Ivan Bankov**  
BSc Mathematical Foundations of Data Science, University of Vienna  
Independent undergraduate project · December 2026

## Overview

This project examines the performance of two machine learning classifiers under controlled distribution shifts in simulated particle-jet data. The classification task is to distinguish W-boson jets from light-quark and gluon jets using high-level jet observables.

Two models are compared: logistic regression and histogram-based gradient-boosted decision trees. In addition to evaluation on unmodified data, the study considers two changes to the evaluation distribution:

1. Gaussian perturbations applied to the groomed jet-mass feature.
2. Changes in the relative proportion of signal and background jets (class-prior shift).

The objective is to compare predictive performance under nominal conditions with sensitivity to these specific shifts.

## Dataset and methodology

The analysis uses the [HLS4ML LHC jet dataset](https://www.openml.org/d/42468), available through OpenML (dataset ID 42468). The full dataset contains 830,000 simulated jets, 16 high-level features and five classes.

A balanced subset of 24,000 jets was selected with random seed `42`:

| Class | Number of jets | Binary label |
| --- | ---: | ---: |
| W boson | 12,000 | 1 (signal) |
| Light quark | 6,000 | 0 (background) |
| Gluon | 6,000 | 0 (background) |

The subset was split into training (60%), validation (20%) and test (20%) sets using stratified sampling.

- **Logistic regression:** `StandardScaler` followed by `LogisticRegression(max_iter=1000)`. The scaler is fitted on training data only.
- **Gradient-boosted trees:** `HistGradientBoostingClassifier` with 150 boosting iterations, learning rate 0.1 and 15 maximum leaf nodes per tree.

Performance was evaluated using accuracy, precision, recall, ROC-AUC, log loss and Brier score. A classification threshold of 0.5 was used for accuracy, precision and recall.

### Distribution-shift experiments

**Jet-mass noise.** Gaussian noise was added to `mass_mmdt` with standard deviation `s × std_train(mass_mmdt)`, where `s ∈ {0, 0.05, 0.10, 0.20, 0.40}`. Perturbed values were clipped at zero. Each condition was evaluated with five random noise realisations. The trained models were not updated.

**Class-prior shift.** Validation observations were reweighted to represent W-jet prevalences of 5%, 10%, 20%, 50% and 80%. This isolates the effect of class proportions under the assumption that the feature distribution within each class remains unchanged.

Model comparison and experiment settings were developed on the validation set. The test set was reserved for final evaluation using those fixed settings.

## Results

### Baseline performance

The following results were obtained on the independent test set (4,800 jets):

| Metric | Logistic regression | Boosted trees |
| --- | ---: | ---: |
| Accuracy | 0.8294 | **0.8744** |
| Precision | 0.8360 | **0.9463** |
| Recall | **0.8196** | 0.7938 |
| ROC-AUC | 0.9094 | **0.9435** |
| Log loss (lower is better) | 0.3764 | **0.2809** |
| Brier score (lower is better) | 0.1195 | **0.0888** |

Boosted trees achieved higher baseline accuracy and ROC-AUC, while logistic regression had slightly higher recall at the fixed 0.5 threshold.

### Robustness to jet-mass noise

At the largest tested noise strength (`s = 0.40`), mean test accuracy across five perturbations was:

| Model | Clean accuracy | Accuracy at s = 0.40 | Change |
| --- | ---: | ---: | ---: |
| Logistic regression | 82.94% | 82.93% | −0.01 percentage points |
| Boosted trees | 87.44% | 80.83% | −6.60 percentage points |

![Accuracy under jet-mass perturbations](figures/test_robustness.png)

Boosted trees showed a larger decline under the specified perturbation. Logistic regression remained approximately stable. These results describe sensitivity to the tested mass-noise model, not robustness to distribution shifts in general. Error bars indicate variation across noise realisations on the same test observations.

### Class-prior shift

When W-jet prevalence was reduced from 50% to 5%, validation precision decreased from 83.86% to 21.47% for logistic regression and from 94.21% to 46.15% for boosted trees. Recall remained unchanged under the class-reweighting procedure.

![Precision under class-prior shift](figures/prior_shift.png)

A [validation calibration plot](figures/calibration_validation.png) is also included. Brier scores are reported as measures of probabilistic prediction quality; they do not measure calibration alone.

## Reproducing the analysis

Requires Python 3.10+ and an internet connection to retrieve the public dataset.

```bash
git clone https://github.com/TeaSet/jet-classifier-reliability.git
cd jet-classifier-reliability

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python run_analysis.py --output-dir outputs
```

The script downloads the dataset, reproduces the sampling and splits, fits both models and saves metrics and figures in `outputs/`.

The [analysis notebook](notebooks/SC001_Analysis.ipynb) provides an interactive version. The original saved results are available under `results/`, and the [research report](report/SC001_Research_Report.pdf) includes a fuller discussion of the experiments and limitations.

Automated Python tests are configured in [GitHub Actions](.github/workflows/tests.yml). Unit tests have passed, and the script has been checked with synthetic mock data. A fresh, independent end-to-end rerun against the full OpenML dataset has not yet been verified. Minor numerical differences may occur between library versions.

## Limitations

This is an exploratory study based on simulated jets, not measured LHC collision data. The mass perturbation is synthetic and is not intended to represent a calibrated detector uncertainty. Only one feature and two model configurations were tested. Repeated perturbations use the same test sample and trained classifiers, so they do not account for variability from new training data or model fitting.

The class-prior analysis uses statistical reweighting rather than newly generated events. Its conclusions depend on the assumption of unchanged class-conditional distributions.

## References

- [OpenML: HLS4ML LHC Jet High-Level Features, dataset 42468](https://www.openml.org/d/42468)
- [HLS4ML LHC jet dataset, Zenodo](https://doi.org/10.5281/zenodo.3602260)
- Duarte et al., *Fast inference of deep neural networks in FPGAs for particle physics*, JINST 13 (2018) P07027. [DOI](https://doi.org/10.1088/1748-0221/13/07/P07027)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)

The dataset is not redistributed in this repository and remains subject to its original terms. The original source code is available under the [MIT License](LICENSE).
