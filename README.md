# Reliability of Machine Learning Classifiers under Distribution Shift in Particle Physics

**Ivan Bankov**  
BSc Mathematical Foundations of Data Science, University of Vienna  
Independent student project, December 2026

## About the project

I'm interested in applying machine learning to particle physics, and I wanted to understand something beyond simply training a model and getting a good accuracy score: **what happens when the data change?**

For this project, I used a public dataset of simulated particle jets and trained two classifiers to distinguish **W-boson jets** from **light-quark and gluon jets**. I compared logistic regression with gradient-boosted decision trees, first on the original data and then under two controlled changes:

- adding artificial noise to the measured jet mass;
- changing the proportion of W-boson jets in the evaluated sample.

The aim was to see whether a model that performs better under normal conditions also remains better when the assumptions about the data no longer hold.

## What I found

On the clean test set, boosted trees performed better than logistic regression. But when I added noise to the groomed jet-mass feature (`mass_mmdt`), their accuracy dropped much more sharply.

| Model | Clean test accuracy | Accuracy with strongest noise |
| --- | ---: | ---: |
| Logistic regression | 82.94% | 82.93% |
| Boosted trees | 87.44% | 80.83% |

The strongest noise setting used a Gaussian perturbation with a standard deviation of `0.4 ×` the training-set standard deviation of jet mass. Each result with noise is the mean of five random perturbations applied to the **same test jets**.

![Accuracy under jet-mass noise](figures/test_robustness.png)

What stood out to me was that **the model with the better initial accuracy was not the more stable one in this experiment**. That does not mean logistic regression is always more robust; it is a result for this particular dataset, feature and type of noise.

I also tested what happens when W-boson jets become less common. For this, I reweighted the validation sample without retraining either model. Precision fell as the W-jet proportion decreased, even though recall stayed the same under this assumption.

![Precision under class-prior shift](figures/prior_shift.png)

Finally, I looked at how meaningful the models' predicted probabilities were. On the clean test data, boosted trees had the lower Brier score (0.0888 versus 0.1195 for logistic regression). I also plotted a [validation calibration curve](figures/calibration_validation.png). The Brier score measures overall probability prediction quality, not calibration alone.

## Data and approach

I used the [HLS4ML LHC jet dataset on OpenML](https://www.openml.org/d/42468). It contains 830,000 simulated jets, with 16 high-level features and five particle categories.

For a manageable binary classification problem, I selected 24,000 jets:

- 12,000 W-boson jets (signal);
- 6,000 light-quark jets and 6,000 gluon jets (background).

I made stratified training, validation and test splits of **60% / 20% / 20%**, using random seed `42`.

The two models were:

- **Logistic regression**, with features standardised using `StandardScaler` fitted only on the training data.
- **Histogram-based gradient-boosted trees**, with 150 boosting iterations, learning rate 0.1 and at most 15 leaves per tree.

I compared accuracy, precision, recall, ROC-AUC, log loss and Brier score. For the noise experiment, I kept the trained models fixed and evaluated five noise strengths (`0`, `0.05`, `0.10`, `0.20`, `0.40`) across five random perturbations. For the class-prior experiment, I reweighted validation jets to represent W-jet proportions from 5% to 80%.

The test set was kept separate while I developed the experiments. I used it for the final evaluation with the already chosen models and noise settings.

## Running the project

The analysis can be run with Python 3.10+ and an internet connection to download the dataset.

~~~bash
git clone https://github.com/TeaSet/jet-classifier-reliability.git
cd jet-classifier-reliability

python -m venv .venv
source .venv/bin/activate
# On Windows: .venv\Scripts\activate

pip install -r requirements.txt
python run_analysis.py --output-dir outputs
~~~

The script downloads the dataset from OpenML, creates the same subset and splits, trains both models and writes the figures and metric tables to `outputs/`.

You can also look through the [Colab-style notebook](notebooks/SC001_Analysis.ipynb), which follows the analysis more interactively.

The repository contains:

- [Research report (PDF)](report/SC001_Research_Report.pdf) and editable LaTeX source in `report/latex/`
- `figures/` — plots from the experiments
- `results/` — original saved result tables
- `run_analysis.py` — standalone reproduction script
- `tests/` and `.github/workflows/tests.yml` — basic automated Python checks

The GitHub Actions tests have passed. I have also tested the analysis script using synthetic mock data, but **a fresh end-to-end rerun against the full OpenML dataset has not yet been independently verified**. Exact numbers may vary slightly across package versions.

## Limitations

This is an undergraduate study using **simulated data**, not actual LHC detector measurements. The added mass noise is a simple artificial perturbation, not a realistic detector uncertainty model. I changed only one feature, compared two model configurations and reused the same held-out observations across five noise trials.

For the class-prior experiment, I assumed that the data distribution within each class stayed unchanged. The results therefore show how these models behave under the **specific shifts I tested**; they should not be taken as claims about all distribution shifts or real detector performance.

## References

- [OpenML: HLS4ML LHC Jet High-Level Features (dataset 42468)](https://www.openml.org/d/42468)
- [HLS4ML jet dataset on Zenodo](https://doi.org/10.5281/zenodo.3602260)
- Duarte et al., *Fast inference of deep neural networks in FPGAs for particle physics*, JINST 13 (2018) P07027. [DOI](https://doi.org/10.1088/1748-0221/13/07/P07027)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)

The dataset is not redistributed here. No software licence has been added yet.
