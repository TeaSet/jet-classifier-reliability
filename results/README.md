# Archived measurements

These CSVs are outputs of the original Colab experiments carried out in December 2026. They are **not** predictions from a new rerun.

- `test_baseline_results.csv`: frozen-model metrics on 4,800 independent test jets.
- `test_noise_robustness.csv`: mean and sample SD over five Gaussian-noise draws on test jets.
- `validation_prior_shift.csv`: importance-weighted precision and recall at different class prevalences on validation jets.

Use `python run_analysis.py --output-dir outputs` to generate a fresh set of CSVs. The script does not overwrite these archived originals. Results can vary slightly across package versions; the original Colab runtime was not pinned in an environment lockfile.
