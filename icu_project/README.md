# Early sepsis prediction in the ICU (MLHC 2026/27, Project 3)

Early prediction of sepsis from irregular, incomplete ICU time series, using the
[PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) data
(Reyna et al., *Crit Care Med* 2020).

Every notebook is self-contained: all the code it needs (download, loading, analysis) is inside it.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name icu-sepsis --display-name "ICU sepsis (.venv)"
```

## Notebooks

| Notebook | Content |
|---|---|
| `notebooks/01_eda.ipynb` | Downloads the data (~315 MB, first run only), builds the locked patient-level split, and runs the exploratory analysis on the development set: raw data, variable types, outliers, transforms, label, missingness, hospital differences, survival view |
| `notebooks/02_baselines.ipynb` | Cleaning, variable/feature screening on training patients (coverage ≥ 20 %, redundancy filter → 29 variables, 123 features), causal online features with never-measured values filled by normal reference values (no NaN in any feature), evaluation pipeline (AUROC, AUPRC, official utility score, calibration, patient-level alarm metrics, patient-bootstrap CIs) and baselines: qSOFA, SIRS, NEWS-like, logistic regression, LightGBM, plus ICULOS / measurement-feature ablations. Runs in ~10 min |
| `notebooks/03_cross_hospital.ipynb` | Cross-hospital generalisation: hospital shift analysis (coverage, value shift, hospital classifier), logistic regression and LightGBM trained on A, B, A+B and tested on A and B, generalisation gaps with paired bootstrap, calibration and alarm policy after transfer, shift-robust feature set. Runs in ~20 min |
| `notebooks/04_survival.ipynb` | Survival framing (adds C-index, IPCW time-dependent AUC, Brier/IBS, calibration slope, NRI/IDI): event/censoring times (follow-up stopped at 56 h, left truncation), person-period data, discrete-time hazard models (time-only, logistic, LightGBM) vs the hourly classifier; AUROC by horizon and landmark, calibration against Kaplan–Meier, challenge metrics, baseline hazard and odds ratios. Runs in ~20 min |
| `notebooks/05_interpretability.ipynb` | Interpretability of the main LightGBM: TreeSHAP (global, groups, beeswarm), group/variable permutation importance, logistic coefficients, agreement between methods, stability across seeds/subsets, deletion test, label-randomisation check, SHAP dependence vs SIRS/SOFA thresholds, temporal SHAP before onset, case studies. Runs in ~20 min |
| `notebooks/06_measurement_process.ipynb` | The lab-ordering process as a point process: inhomogeneous Poisson vs self-exciting (Hawkes) model of lab values per hour fitted per hospital without outcomes, excess ordering intensity before onset, intensity features vs raw measurement features vs physiology only, within-hospital and A↔B transfer with target-normalised intensity. Runs in ~25 min |

## Outputs

| Path | Content |
|---|---|
| `data/splits/split_v1.csv` | Locked patient-level split: 20 % of each hospital held out as test, stratified by sepsis (seed 2026). **Commit this file; never regenerate it.** |
| `data/splits/dev_inner_v1.csv` | Train / validation split of the development patients (80 / 20, written by `02_baselines.ipynb`) |
| `figures/eda/` | Figures written by `01_eda.ipynb` |
| `figures/baselines/` | Figures and `baseline_results_val.csv` written by `02_baselines.ipynb` |
| `figures/measurement_process/` | Figures written by `06_measurement_process.ipynb` |
| `figures/interpretability/` | Figures written by `05_interpretability.ipynb` |
| `figures/survival/` | Figures written by `04_survival.ipynb` |
| `figures/cross_hospital/` | Figures and `cross_hospital_results_val.csv` written by `03_cross_hospital.ipynb` |

## Reproduce

Run the notebooks **one at a time**: each needs up to ~13 GB of RAM.

```bash
cd notebooks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=icu-sepsis 01_eda.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=icu-sepsis --ExecutePreprocessor.timeout=3600 02_baselines.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=icu-sepsis --ExecutePreprocessor.timeout=5400 03_cross_hospital.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=icu-sepsis --ExecutePreprocessor.timeout=7200 04_survival.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=icu-sepsis --ExecutePreprocessor.timeout=7200 05_interpretability.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=icu-sepsis --ExecutePreprocessor.timeout=7200 06_measurement_process.ipynb
```

Data licence: ODC Open Database License (ODbL). Raw data is not stored in this repository.
