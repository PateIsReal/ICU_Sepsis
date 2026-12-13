# Early sepsis prediction in the ICU

Machine Learning for Healthcare, UC3M 2026/27, Project 3.

Can routine ICU data warn the care team that a patient will develop sepsis in the next 1–6 hours? This project tries
to answer that with the [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) data
(Reyna et al., *Crit Care Med* 2020): hourly records of 40,336 ICU stays from two US hospitals (A: 20,336 stays,
B: 20,000 stays).

All models are built on hospital A. Hospital B is kept aside, and 4,000 of its patients are used only once, as the
final test.

## What we found

- **About half of sepsis patients can be warned in time.** Our best model, a simple Random Forest, raised an alarm
  1–6 hours before sepsis for 109 of 228 sepsis patients in hospital B (48%). For comparison, every model was
  allowed to alarm on at most 1 in 5 patients who never develop sepsis.
- **Complex models did not beat it.** Logistic regression, LightGBM, KAAM and KANs, GRUs, attention models,
  rolling-history features, VAE and diffusion imputation, synthetic patients and ensembles all warned between 15%
  and 48% of sepsis patients. The best ones are within noise of each other and catch mostly the same patients.
- **Knowing *whether* a test was done matters more than its value.** Removing the "was it measured?" flags costs
  17–21 points, and better imputation does not win them back. Doctors order tests when they are worried, and the
  model learns that worry. About a third of what the models use is this kind of clinician behaviour, and it is the
  part that transfers worst between hospitals.
- **Some patients are almost impossible to warn.** 41% of sepsis patients are missed by every model. Most of them
  develop sepsis early, with few lab results and near-normal vital signs, and 28% of them were already septic when
  they arrived in the ICU.
- **Moving between hospitals costs accuracy.** Models lose 0.05–0.07 AUROC from one hospital to the other, and the
  alarm threshold must be re-tuned in each hospital.
- **Alarms can be made bearable.** An 8-hour snooze cuts alarms about six-fold without missing more patients.
- **The label itself has limits.** It requires *suspected infection* (antibiotics and a culture), which the data do
  not contain. The organ-dysfunction criteria we can rebuild are also met by 28–42% of patients who never develop
  sepsis (chapter 02b).

## How the notebooks are organised

The 30 notebooks read as one story. Each one starts by saying where we are and what question it asks, and ends with
a link to the next chapter. Each notebook is self-contained: all the code it needs is inside it, so there is no
`src/` package. The only script in the repository draws the poster.

| # | Notebook | What it asks |
|---|---|---|
| | **Part I: The problem and the data** | |
| 1 | `01_eda` | What does an ICU record look like, what is missing, and how do the two hospitals differ? Downloads the data on its first run. |
| 2 | `02_baselines` | How far do clinical scores (qSOFA, SIRS) and simple models get? Includes the official challenge utility score. |
| 3 | `02b_sepsis_criteria` | Does the label match the clinical definition of sepsis? |
| | **Part II: When does sepsis start?** | |
| 4 | `03_time_to_sepsis` | How long until sepsis starts, and what changes in the hours before? |
| 5 | `04_survival` | The same question as survival analysis: Kaplan–Meier, C-index, time-dependent AUC. |
| | **Part III: Does a model travel to another hospital?** | |
| 6 | `03_cross_hospital` | Train on A, B or both, test on both. How different are the hospitals? |
| 7 | `07_feature_binning` | Supervised (MDL) binning of the measurements. |
| 8 | `08_train_A_test_B` | Train on A, test on B with ten selected measurements. |
| 9–11 | `08a`, `08b`, `08c` | Logistic regression, LightGBM and Random Forest, from A to B. |
| 12–14 | `09a`, `09b`, `09c` | The same three models, from B to A. |
| | **Part IV: Why does the model raise an alarm?** | |
| 15 | `05_interpretability` | SHAP, permutation importance, case studies. |
| 16 | `06_measurement_process` | Lab ordering as a process of its own: clinician behaviour vs physiology. |
| | **Part V: A sharper question, onset in the next six hours** | |
| 17 | `10_kaam` | An additive spline model (KAAM) vs logistic regression, LightGBM and Random Forest. |
| 18 | `11_gru` | A GRU that sees which values were measured and when. |
| 19 | `12_gru_onset_timing` | Can a GRU say *which* hour sepsis will start? |
| 20 | `13_imbalance_synthetic_gru` | Class weights, balanced sampling and synthetic patients. |
| 21 | `14_rolling_lightgbm` | Rolling-window features and an undersampling ensemble (a published challenge method). |
| 22 | `15_rolling_random_forest` | Rolling history for the Random Forest. |
| | **Part VI: New tools, and what everything says** | |
| 23 | `16_vae_imputation` | Does a VAE fill the gaps better, and are the flags still needed? |
| 24 | `17_kan` | A two-layer KAN vs an additive one. |
| 25 | `18_diffusion_imputation` | Diffusion-model imputation vs the VAE. |
| 26 | `19_lactate_paradox` | Why does lactate look protective? (Stale copied-forward values.) |
| 27 | `20_septic_at_admission` | Patients already septic in their first ICU hour. |
| 28 | `21_alarm_policy` | From risk scores to alarms: persistence and snooze. |
| 29 | `22_attention` | An attention model over raw measurements, and whether attention agrees with SHAP. |
| 30 | `23_synthesis` | All methods side by side. |

Two data pipelines are used. They lead to the same conclusions, but their numbers can't be compared directly:

- **Ten measurements** (01–02, 03_time_to_sepsis, 08–23): respiratory rate, lactate, FiO2, systolic blood pressure,
  O2 saturation, bicarbonate, heart rate, pH, alkaline phosphatase and haematocrit. Chapters 10–23 predict onset in
  the next six hours and share the same 4,000 test patients from hospital B.
- **Extended features** (03_cross_hospital, 04–07): 35 cleaned variables turned into 123–168 features.

## Where each part of the assignment is answered

| Assignment item | Notebooks |
|---|---|
| (a) Missing data: carry-forward with flags, sequence models, attention, generative imputation | 06, 11, 16, 18, 19, 22, 23 |
| (b) Generalisation from one hospital to the other | 03_cross_hospital, 08–09, and every A → B test in 10–23 |
| (c) Problem definition, warning horizon, hourly vs patient-level metrics | 02, 02b, 03_time_to_sepsis, 04, 12, 14–15, 20 |
| (d) Calibration and alarm policy | 02, 03_cross_hospital, 10–23, and especially 21 |
| (e) Clinical baselines (qSOFA, SIRS) and clinical plausibility | 02, 02b, 05, 17, 19, 20, 23 |
| Interpretability | 05, 06, 10, 17, 19, 22 |
| Reproducing a published method | 14 |
| Pitfalls: patients septic at admission; the label needs information the data do not have | 03_time_to_sepsis, 20; 02b |
| A0 poster | `poster/poster_A0.pdf` |

## Setup

Everything runs in one Python environment, `.venv` (Python 3.12). A GPU is optional: the PyTorch chapters
(11–13 and 16–22) also run on a CPU, just more slowly.

From the repository root (the folder that contains `icu_project/`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r icu_project/requirements.txt
.venv/bin/python -m ipykernel install --user --name icu-sepsis --display-name "ICU sepsis (.venv)"
```

All notebooks are set to use this `icu-sepsis` kernel.

## Reproducing every figure and table

Each notebook re-creates its own tables and figures when you run it from top to bottom. Figures are saved to
`figures/<chapter>/`, and some saved model scores go to `data/results/`.

A few chapters depend on earlier ones:

1. Run `01_eda` first. It downloads the data (about 315 MB) and writes the merged files every later chapter reads.
2. Run `03_cross_hospital` before `04`–`07`. It builds the feature cache they use.
3. Run `16` to `23` in order. Later chapters read the saved results of earlier ones.

Each notebook can use up to about 13 GB of RAM, so run them **one at a time**. This loop runs all of them in a valid
order:

```bash
cd notebooks
for nb in 01_eda 02_baselines 02b_sepsis_criteria 03_time_to_sepsis 03_cross_hospital 04_survival \
          05_interpretability 06_measurement_process 07_feature_binning 08_train_A_test_B \
          08a_logistic_regression 08b_lightgbm 08c_random_forest 09a_logistic_regression 09b_lightgbm \
          09c_random_forest 10_kaam 11_gru 12_gru_onset_timing 13_imbalance_synthetic_gru \
          14_rolling_lightgbm 15_rolling_random_forest 16_vae_imputation 17_kan 18_diffusion_imputation \
          19_lactate_paradox 20_septic_at_admission 21_alarm_policy 22_attention 23_synthesis; do
  ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=icu-sepsis --ExecutePreprocessor.timeout=7200 $nb.ipynb
done
```

On a laptop with an RTX 4060 GPU, chapters 16–23 take a few minutes each (22 takes about 8). Chapters 02–06 take
10–25 minutes each on the CPU. Random seeds are fixed, and the patient split is saved in
`data/splits/split_v1.csv`, so the same patients are always in the test set.

To rebuild the poster, run this from `icu_project/`:

```bash
../.venv/bin/python poster/poster_A0.py
```

The numbers on the poster are typed in from the notebooks. `poster/poster_text.md` lists each one with the notebook
it comes from.

## What's in the folders

| Path | What it holds |
|---|---|
| `notebooks/` | The 30 chapters |
| `figures/` | Figures and tables written by the notebooks, one folder per chapter |
| `data/splits/` | The fixed patient splits: `split_v1.csv` (20% of each hospital held out as test, stratified by sepsis, seed 2026) and `dev_inner_v1.csv` (train/validation inside the development set). Never regenerate these. |
| `data/raw/`, `data/processed/` | Downloaded and merged data. Not in the repository; `01_eda` and `03_cross_hospital` create them. |
| `data/results/` | Saved hospital B scores from chapters 16–18 and 22, read by later chapters |
| `poster/poster_A0.pdf` | **The submitted poster**: A0 portrait, drawn by `poster/poster_A0.py`. `poster_text.md` has its text and sources. |
| `poster/poster_landscape.*` | The same poster laid out as A0 landscape |
| `poster/poster_landscape_draft.*` | An earlier draft of the poster layout |

## Data licence

The PhysioNet/CinC Challenge 2019 data are released under the Open Database License (ODbL). The raw data are not
stored in this repository; `01_eda` downloads them.

Data licence: ODC Open Database License (ODbL). Raw data is not stored in this repository.
