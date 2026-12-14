# Reliability of Machine Learning Classifiers under Distribution Shift in Particle Physics

**Ivan Bankov**  
BSc Mathematical Foundations of Data Science, University of Vienna  
Independent undergraduate research · December 2026

I investigated how two binary jet classifiers behave when the data used to evaluate them differs from the original training distribution. The task was to distinguish simulated **W-boson jets** from **light-quark and gluon jets** using high-level jet observables. I compared logistic regression with histogram-based gradient-boosted trees under two controlled changes: noise added to groomed jet mass, and changes in W-jet prevalence.

This is a small, reproducible benchmark study, **not** an analysis of actual LHC detector data or a detector-calibrated uncertainty model.

## Main result

Boosted trees classified the unperturbed test jets more accurately, but they were much more sensitive to the particular mass perturbation used here. Mean test accuracy at the largest noise strength (`0.4 ×` the training-set standard deviation of `mass_mmdt`) was:

| Model | Clean test accuracy | Noisy test accuracy | Change |
|---|---:|---:|---:|
| Logistic regression | 82.94% | 82.93% | −0.01 percentage points* |
| Gradient-boosted trees | 87.44% | 80.83% | −6.60 percentage points* |

*Rounded table values. Exact results are in `results/test_noise_robustness.csv`, where logistic regression changes from `0.829375` to `0.829250` (−0.0125 percentage points) and boosted trees from `0.874375` to `0.808333` (−6.6042 percentage points). These values represent five perturbation realisations on the **same test observations**; the error bars do not measure variation from new data samples or model retraining.

![Accuracy under mass noise](figures/test_robustness.png)

## Other findings

**Class-prior shift.** I reweighted validation jets to represent W-jet prevalences between 5% and 80% without changing the model or the jets themselves. Precision changed strongly while recall stayed constant under this pure-prior-shift assumption.

![Precision as class prevalence changes](figures/prior_shift.png)

**Probability quality.** On the independent clean test split, the Brier score was **0.1195** for logistic regression and **0.0888** for boosted trees. The Brier score combines discrimination and calibration; it is not a pure calibration measure. A validation reliability diagram is available in [`figures/calibration_validation.png`](figures/calibration_validation.png).

## Data and methods

- **Source:** [`hls4ml_lhc_jets_hlf`, OpenML dataset 42468](https://www.openml.org/d/42468); original dataset described at [Zenodo, DOI:10.5281/zenodo.3602260](https://doi.org/10.5281/zenodo.3602260).
- **Original dataset:** 830,000 simulated jets, 16 high-level numerical features, five classes (`q`, `g`, `w`, `z`, `t`).
- **Research subset:** 12,000 W signal jets and 12,000 background jets (6,000 light-quark, 6,000 gluon), sampled with seed `42`.
- **Splits:** 14,400 training, 4,800 validation, 4,800 held-out test; two stratified splits with the same seed.
- **Logistic regression:** `StandardScaler()` and `LogisticRegression(max_iter=1000, random_state=42)` in one fitted pipeline. Scaling is learned **only from training data**.
- **Boosted trees:** `HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False, random_state=42)`.
- **Evaluation threshold:** `0.5` for predicted classes. ROC-AUC, log loss and Brier score use predicted probabilities.
- **Mass-noise stress test:** add a zero-mean Gaussian perturbation to `mass_mmdt`, scaled by the *training-set* mass standard deviation, then clip to a minimum of 0; strengths `0, 0.05, 0.10, 0.20, 0.40`, with five fixed random seeds.
- **Class-prior shift:** statistical reweighting on validation data at signal prevalences `0.05, 0.10, 0.20, 0.50, 0.80`. This assumes the distribution of features within each class remains unchanged.

## Reproduce the analysis

Requires Python 3.10+ and an internet connection to fetch the public dataset.

```bash
# First, download and extract this repository, or clone it after publication.
cd jet-classifier-reliability
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_analysis.py --output-dir outputs
```

After the repository is published, you can alternatively clone its actual GitHub URL. The project is distributed as a ZIP until a live URL is available.

The script downloads OpenML 42468, reproduces the class sampling and stratified splits, trains both models, and creates the metrics and five figures in `outputs/`. No credentials or private data are required. The source dataset is **not redistributed** in this repository. Outputs may differ slightly if NumPy/scikit-learn versions change; the original Colab environment was not locked to exact library builds.

For an interactive version, see [`notebooks/SC001_Analysis.ipynb`](notebooks/SC001_Analysis.ipynb). The `results/` folder contains the original saved research outputs and is kept separate from newly generated files.

## Repository guide

```text
.
├── README.md
├── run_analysis.py               # reproducible standalone experiment
├── requirements.txt
├── requirements-dev.txt
├── .github/workflows/tests.yml    # basic CI checks
├── notebooks/
│   └── SC001_Analysis.ipynb      # clean notebook version
├── results/                      # original measured CSV outputs
├── figures/                      # original figures, PNG
├── report/
│   ├── SC001_Research_Report.pdf
│   └── latex/                    # editable paper source
├── tests/
└── CITATION.cff
```

## Code checks and versioning

`python -m pip install -r requirements-dev.txt` followed by `python -m pytest -q` runs the offline unit checks. The experiment script has also been smoke-tested end-to-end using **synthetic mock data**; that check does not verify a fresh download of the real OpenML dataset. To verify exact real-data reproducibility, rerun the analysis using the public OpenML source and compare the resulting `outputs/` tables to the archived `results/`.

No software licence is assigned in this repository yet; publishing code publicly does not automatically grant others reuse rights.

## Limitations

The data are simulated; no physical detector calibration is applied. Mass noise is synthetic and changes only one feature. The study considers one sample, two model configurations, and five perturbation realisations; the trials share the same held-out jets and the same trained models. Class prevalence changes are modelled by reweighting, not by regenerating collider events. Results should not be generalised to all distribution shifts or LHC detector performance.

## References and attribution

- [OpenML 42468: `hls4ml_lhc_jets_hlf`](https://www.openml.org/d/42468).
- [HLS4ML LHC Jet dataset (Zenodo)](https://doi.org/10.5281/zenodo.3602260).
- Duarte et al., *Fast inference of deep neural networks in FPGAs for particle physics*, JINST 13 (2018) P07027. [DOI](https://doi.org/10.1088/1748-0221/13/07/P07027).
- Scikit-learn documentation: [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), [Histogram gradient boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting), [Calibration](https://scikit-learn.org/stable/modules/calibration.html).

**Status:** Preliminary independent undergraduate research report (December 2026). This is not an official CERN or University of Vienna publication.
