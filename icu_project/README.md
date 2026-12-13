# Early sepsis prediction in the ICU (MLHC 2026/27, Project 3)

Early prediction of sepsis from irregular, incomplete ICU time series, using the
[PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) data
(Reyna et al., *Crit Care Med* 2020): 40,336 ICU stays from two hospitals (A: 20,336, B: 20,000), one row per hour.

The notebooks are written as one story in 30 chapters. Each notebook starts with a *Where we are / This chapter's
question / Short answer* cell, ends with a link to the next chapter, and is self-contained: all the code it needs is
inside it (no `src/` package). The only script in the repository draws the poster.

## The answer in one paragraph

On 4,000 unseen Hospital B patients, with the target *sepsis onset within the next 1–6 hours* and a budget of at most
20 % of non-sepsis stays alerted, a shallow Random Forest on ten carried-forward measurements plus "never measured yet"
flags warns 47–48 % of sepsis stays in time, and 56 % of the stays whose onset is after admission when it is trained without the 18 % of B sepsis patients who were already septic at admission. As an alarm system, an 8-hour snooze cuts alarms about six-fold at no cost in detection, and requiring two hours above the line detects 5 points more. Logistic regression, LightGBM, KAAM and KANs, GRUs, an attention model over raw measurements, rolling-history
features, VAE and diffusion imputation, synthetic patients and ensembles all land between 15 % and 48 %. The
top models are within noise of each other, and they catch mostly the same patients. Two things matter more than the
choice of model. First, *whether* a value was measured: removing the missingness flags costs 17–21 points, and better
imputation does not win them back. Second, *when* onset happens: 41 % of sepsis stays are missed by every model. Most
of them have early onset, few labs and near-normal vital signs, and 28 % of them were already septic at admission. Models lose 0.05–0.07 AUROC between hospitals, and
about a third of what they use is clinician behaviour (which tests are ordered, and when). That part transfers worst. Even lactate carries its signal through *when* it is ordered, not its value. Its apparent protective effect comes from stale carried-forward values. Part of this is built into the label: it requires *suspected infection* (antibiotics and a culture), which the data do not contain, while the organ-dysfunction criteria we can rebuild are also met by 28–42 % of never-septic stays (chapter 02b).

## Reading order

| # | Notebook | Question | Kernel |
|---|---|---|---|
| | **Part I — The problem and the data** | | |
| 1 | `01_eda.ipynb` | What does an ICU record look like, what is missing, how do the hospitals differ? Downloads the data (~315 MB, first run only) and writes `data/processed/processed_set{A,B}.csv` | `icu-sepsis` |
| 2 | `02_baselines.ipynb` | How far do clinical scores (qSOFA, SIRS) and simple models get? Official utility score, ICULOS shortcut | `icu-sepsis` |
| 3 | `02b_sepsis_criteria.ipynb` | Does the label match the clinical definition? SIRS, qSOFA and a partial SOFA rebuilt from the data; how many never-septic patients meet them | `ds_env` |
| | **Part II — *When* does sepsis start?** | | |
| 4 | `03_time_to_sepsis.ipynb` | How long until sepsis starts, what changes before onset, how lab ordering changes, discrete-time hazard with change features, direct 6/12/24 h risk models | `ds_env` |
| 5 | `04_survival.ipynb` | Survival framing: Kaplan–Meier, C-index, IPCW time-dependent AUC, calibration by horizon | `icu-sepsis` |
| | **Part III — Does a model travel to another hospital?** | | |
| 6 | `03_cross_hospital.ipynb` | Train on A / B / A+B, test on both; hospital shift and hospital classifier. Builds the cached `data/processed/hourly.parquet` | `icu-sepsis` |
| 7 | `07_feature_binning.ipynb` | Supervised (MDL) binning of the measurements | `icu-sepsis` |
| 8 | `08_train_A_test_B.ipynb` | Train on A, test on B with ten selected measurements; check whether MDL bins are appropriate given impossible values and imbalance | `icu-sepsis` |
| 9–11 | `08a_logistic_regression`, `08b_lightgbm`, `08c_random_forest` | The three model families, A → B | `icu-sepsis` |
| 12–14 | `09a_logistic_regression`, `09b_lightgbm`, `09c_random_forest` | The same, B → A | `icu-sepsis` |
| | **Part IV — Why does the model raise an alarm?** | | |
| 15 | `05_interpretability.ipynb` | TreeSHAP, permutation importance, stability, temporal SHAP, SIRS/SOFA thresholds, case studies | `icu-sepsis` |
| 16 | `06_measurement_process.ipynb` | Lab ordering as a point process (Poisson vs Hawkes); clinician behaviour vs physiology | `icu-sepsis` |
| | **Part V — A sharper question: onset in the next six hours** | | |
| 17 | `10_kaam.ipynb` | Spline KAAM (additive one-layer KAN) vs logistic, LightGBM, Random Forest | `icu-sepsis` |
| 18 | `11_gru.ipynb` | GRU with masks and time since last measurement (GRU-D-like) | `ds_env` (GPU) |
| 19 | `12_gru_onset_timing.ipynb` | Can a GRU say *which* hour onset will come? | `ds_env` (GPU) |
| 20 | `13_imbalance_synthetic_gru.ipynb` | Class weights, balanced sampling, synthetic patients from a conditional VAE | `ds_env` (GPU) |
| 21 | `14_rolling_lightgbm.ipynb` | Rolling-window features and an undersampling ensemble (Yu et al. 2019 challenge method) | `icu-sepsis` |
| 22 | `15_rolling_random_forest.ipynb` | Observation context and rolling history for the Random Forest | `icu-sepsis` |
| | **Part VI — New tools, and what everything says** | | |
| 23 | `16_vae_imputation.ipynb` | HI-VAE-style imputation: better values, but are the missingness flags still needed? | `ds_env` (GPU) |
| 24 | `17_kan.ipynb` | Two-layer KAN vs additive KAN; learned curves vs SIRS/qSOFA thresholds | `ds_env` (GPU) |
| 25 | `18_diffusion_imputation.ipynb` | CSDI-style diffusion imputation vs the VAE | `ds_env` (GPU) |
| 26 | `19_lactate_paradox.ipynb` | Why lactate looks protective (stale carried-forward values, time in ICU, ICU type) and whether fresh-lactate inputs fix the models | `ds_env` (GPU) |
| 27 | `20_septic_at_admission.ipynb` | Patients already septic in the first ICU hour: how many, how much of the "missed" result they explain, retraining without them, an admission screen | `ds_env` |
| 28 | `21_alarm_policy.ipynb` | From risk to alarms: persistence, 8-h snooze, rising-risk rule, three-tier watch/alarm display; alarms per 100 patient-days and per true case | `ds_env` |
| 29 | `22_attention.ipynb` | Attention over raw measurement tokens (SeFT/mTAN family), a times-only version, attention vs exact Shapley values and occlusion, case study | `ds_env` (GPU) |
| 30 | `23_synthesis.ipynb` | All methods side by side: real differences, patient overlap, stays every model misses, ensemble | `ds_env` |

Two data pipelines are used. They give comparable conclusions, but their numbers are not directly comparable:

- **Ten measurements** (01–02, 03_time_to_sepsis, 08–23): Resp, Lactate, FiO2, SBP, O2Sat, HCO3, HR, pH, Alkalinephos, Hct from
  `processed_set{A,B}.csv`. Chapters 10–23 use the six-hour target and the same 4,000 Hospital B test patients from
  `split_v1.csv`. Chapters 03_time_to_sepsis and 16–23 also set physiologically impossible values to missing.
- **Extended features** (03_cross_hospital, 04–07): 35 cleaned variables and 123–168 causal online features from
  `hourly.parquet`, with the locked development split.

## Assignment map

| Project 3 item | Where |
|---|---|
| (a) Missingness: LOCF + masks vs sequence models vs attention over irregular tokens vs generative imputation | 06, 11, 16, 18, 19, 22, 23 |
| (b) Cross-hospital generalisation | 03_cross_hospital, 08–09, every A → B evaluation in 10–23 |
| (c) Problem definition, horizon, hourly vs patient-level metrics | 02, **02b** (what the label means), 03_time_to_sepsis, 04, 12, 14–15, 20 |
| (d) Calibration and alarm policy | 02, 03_cross_hospital, 10–23 (threshold set on A validation, applied to B), **21** (persistence, snooze, abstention, alarms per true case) |
| (e) Clinical baselines (qSOFA, SIRS) and clinical plausibility | 02, 02b, 05, 17, 19, 20, 23 |
| Interpretability (temporal SHAP, masks vs values, attention vs SHAP, case studies) | 05, 06, 10, 17, 19, 22 |
| Published baseline reproduction | 14 |
| Pitfall: patients septic at admission | 03_time_to_sepsis, 20 |
| Pitfall: the label needs suspected infection, which is not in the data | 02b |
| A0 poster (portrait) | `poster/poster_A0.pdf`, drawn by `poster/poster_A0.py`; its text, numbers and sources are in `poster/poster_text.md` |

## Setup

Two Python environments are used. CPU notebooks run in `.venv` (kernel `icu-sepsis`), and the PyTorch notebooks run
in an environment with CUDA (kernel `ds_env`). A GPU is optional, but without one 16–18 are slow.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name icu-sepsis --display-name "ICU sepsis (.venv)"
```

```bash
python3 -m venv ds_env
ds_env/bin/pip install torch numpy pandas pyarrow scipy scikit-learn matplotlib ipykernel nbconvert segno pillow
ds_env/bin/python -m ipykernel install --user --name ds_env --display-name "Python (ds_env)"
```

## Outputs

| Path | Content |
|---|---|
| `data/splits/split_v1.csv` | Locked patient-level split: 20 % of each hospital held out as test, stratified by sepsis (seed 2026). **Commit this file; never regenerate it.** |
| `data/splits/dev_inner_v1.csv` | Train / validation split of the development patients (80 / 20) |
| `data/processed/` | `processed_set{A,B}.csv` (from 01) and the cached `hourly.parquet` (from 03_cross_hospital, rebuilt by 04–06 if missing); not committed |
| `data/results/` | Hospital B scores of 16–18 and 22 and the VAE imputation table of 16, read by 18, 20, 22 and 23; `03_test_done_flags.csv` from 03_time_to_sepsis |
| `poster/poster_A0.pdf` | **The submitted poster**: A0 portrait (841 × 1189 mm, vector PDF), with `poster_A0_preview.png`. Drawn with Matplotlib by `poster/poster_A0.py` in a few seconds. Uses the logo in `poster/assets/` and a QR code to the repository; every number on it is listed with its source notebook in `poster/poster_text.md` |
| `poster/poster_landscape.{py,pdf}` | The same content laid out as A0 landscape (alternative version) |
| `poster/poster_landscape_draft.{py,pdf}` | An earlier hand-made draft of the poster layout, kept for reference |
| `figures/{eda,baselines,sepsis_criteria,time_to_sepsis,cross_hospital,survival,interpretability,measurement_process}/` | Figures and result tables written by 01, 02, 02b, 03_time_to_sepsis, 03_cross_hospital, 04, 05 and 06 |

## Reproduce every figure and table

Every figure and table is produced by the notebooks themselves: running a notebook top to bottom re-creates the
tables printed in it and writes its figures to `figures/<chapter>/` (and saved scores to `data/results/`).
Run the notebooks **one at a time** (each needs up to ~13 GB of RAM), in this order:

1. `01_eda` first: it downloads the data (~315 MB) and writes `data/processed/processed_set{A,B}.csv`, which every later
   chapter reads.
2. `03_cross_hospital` before `04`–`07`: it builds the cached `data/processed/hourly.parquet`.
3. `16` → `23` in that order: 18 reads 16's imputation table; 20, 22 and 23 read the saved scores of 16–18 and 22.

All notebooks, in a valid order, with their kernel (`icu-sepsis` = `.venv`, `ds_env` = PyTorch environment):

```bash
cd notebooks
run() { jupyter nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.kernel_name=$1 --ExecutePreprocessor.timeout=7200 $2.ipynb; }
for nb in 01_eda 02_baselines 03_cross_hospital 04_survival 05_interpretability 06_measurement_process \
          07_feature_binning 08_train_A_test_B 08a_logistic_regression 08b_lightgbm 08c_random_forest \
          09a_logistic_regression 09b_lightgbm 09c_random_forest 10_kaam 14_rolling_lightgbm 15_rolling_random_forest; do
  run icu-sepsis $nb
done
for nb in 02b_sepsis_criteria 03_time_to_sepsis 11_gru 12_gru_onset_timing 13_imbalance_synthetic_gru \
          16_vae_imputation 17_kan 18_diffusion_imputation 19_lactate_paradox 20_septic_at_admission \
          21_alarm_policy 22_attention 23_synthesis; do
  run ds_env $nb
done
```

On an RTX 4060 Laptop GPU, 16–23 take a few minutes each (22 about 8 minutes). 02–06 take 10–25 minutes each on CPU.
Random seeds are fixed (split seed 2026), and the locked test split `data/splits/split_v1.csv` is committed.

The poster is then rebuilt from its script (the numbers on it are typed in from the notebooks, see `poster_text.md`):

```bash
ds_env/bin/python poster/poster_A0.py
```

Data licence: ODC Open Database License (ODbL). Raw data is not stored in this repository.
