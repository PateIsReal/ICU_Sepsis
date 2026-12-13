# Poster text: Can Routine ICU Data Warn of Sepsis 1–6 Hours Before Estimated Onset?

Nutdaya Tipdubpai · Machine Learning for Healthcare · Project 3 · UC3M 2026/27

Written for a reader who knows nothing about the project. Numbers come from the notebooks (source in brackets) and from the raw PhysioNet files.

## Top boxes
* **48 of 100**: sepsis patients warned in time. Our best model raised an alarm 1–6 h before sepsis for 109 of 228 patients in the test hospital. (nb 16, 20, 23)
* **2.5×**: doctors’ testing beats test results. Hiding when tests were ordered hurt the model 2.5 times more than hiding the results (AUROC drop 0.089 vs 0.036). (nb 05)
* **1 in 3**: warnings lost in a new hospital. With the alarm setting from hospital A, the same model warned 76 instead of 109 patients in hospital B. (nb 20, 21)

## 1 Sepsis and our goal
Sepsis is life-threatening organ failure caused by the body’s own reaction to an infection (Sepsis-3) [2]. It is one of the leading causes of death in intensive care, and every hour of delayed treatment increases the risk of dying.

ICU computers already record vital signs about every hour and blood tests whenever a doctor orders one. Could these routine data warn the team before sepsis starts? The data are messy: most values are missing, because tests are only done when someone is worried.

**Our goal:** every hour, flag patients whose sepsis is likely to start in the next 1–6 hours, without flooding staff with alarms.

**To reach it, we want to find out:**
* Missing data: whether the fact that a test was (not) done is useful, and how to fill the gaps;
* Two hospitals: whether a model built in one hospital still works in another;
* Timing: how far ahead we can warn, and whether to count hours or patients;
* Alarms: how to turn a risk score into alarms staff can live with;
* Bedside score: whether the models beat the simple qSOFA score;
* Explanation: whether the model reads the patient’s body or the doctors’ behaviour.

## 2 Data: two US hospitals (PhysioNet/CinC 2019 [1])
| | A | B |
|---|---|---|
| ICU stays | 20,336 | 20,000 |
| Developed sepsis | 8.8% | 5.7% |
| Median age | 65 y | 62 y |
| Median stay | 39 h | 38 h |

We build every model on hospital A and test it once on 4,000 unseen stays from hospital B (228 with sepsis).

**Both hospitals mix medical and surgical ICUs.** A: medical 26%, surgical 27%, unit not recorded 47%. B: 35% / 35% / 30%. Neither hospital is a single ICU type, and A leaves the unit blank for almost half of its stays.

**Vital signs every hour, blood tests rarely.** Average hours between two measurements (A / B): heart rate 1.08 / 1.14; temperature 2.96 / 2.95; glucose 8.2 / 4.5; FiO2 7.0 / 43.5; pH 8.7 / 45.5; lactate 29.4 / 52.6; bicarbonate 12.3 / 500.
→ Hospital B almost never measures bicarbonate, pH or FiO2. A model that relies on these tests will struggle there.

**What counts as “warned in time”?** A sepsis patient counts as warned if at least one alarm sounds in the 6 hours before sepsis starts. To compare models fairly, every model may alarm on at most 1 in 5 patients who never develop sepsis.

## 3 Methodology (pipeline)
1. **Collect.** Hourly records of 40,336 ICU stays. Hospital A to build, hospital B kept aside for the final test. Patients never appear in both.
2. **Prepare.** Fix units and impossible values. Onset = first sepsis label + 6 h [1], checked against Sepsis-3 [2, 3]. Carry each last value forward and add a “was it measured?” flag.
3. **Train 27 models on A.** Simple: logistic regression, binned inputs [4], LightGBM, Random Forest. Longer history: rolling windows [5]. Smooth curves: KAAM [6], KAN [7]. Sequences: GRU [12, 13], attention [8, 9]. Gap filling: VAE [10], diffusion [11].
4. **Set the alarm on A.** Choose each model’s threshold on A so that at most 1 in 5 non-sepsis patients get an alarm. Try alarm rules: persistence and snooze.
5. **Test once on B.** Per hour: AUROC, average precision, challenge utility. Per patient: warned in time? 95% intervals by resampling patients.
6. **Explain.** SHAP values, scrambling test timing vs test values, and a look at the patients every model missed.

→ A is only used to build and tune; B is opened once, so the test result is honest.

## 4 Results on hospital B
**① The best model: a simple forest.** Sepsis patients warned in time (of 228): Random Forest + flags 109 (48%); diffusion imputation + flags 103 (45%); logistic regression 95 (42%); LightGBM 92 (40%); rolling LightGBM ensemble 81 (36%); GRU 80 (35%); attention 63 (28%). (nb 23 leaderboard)
→ Best: a Random Forest given the latest value of 10 measurements plus a “was it measured?” flag for each. It warned 48% of sepsis patients 1–6 h early. Deep sequence models did not beat it.
For reference, on the original challenge task LightGBM ranked hours with AUROC 0.72 (0.5 = coin flip, 1 = perfect), the bedside qSOFA score only 0.58. Predictions were well calibrated (ECE 0.003). Warning 12 h ahead is harder than 3 h (0.76 vs 0.83). (nb 02, 02b, 03)

**② Good hourly scores ≠ more patients warned.** Standard metrics (AUROC, AP) grade every hour separately. A model can score well by being very sure about the same few patients hour after hour, while missing others. Example: 30 confident hours for one patient count 30 times, but warn only one person. Rolling LightGBM ensemble: AP 0.0344, 81 patients warned; Random Forest + flags: AP 0.0292, 109 warned.
→ The ensemble had the best hourly score but warned 28 fewer patients. Judge alarms by patients, not by hours.

**③ Knowing a test was done beats filling gaps.** A “was it measured?” flag is 1 when a new value arrived, 0 when it was copied forward. Patients warned by the same forest, without → with flags: carry forward 70 → 109; VAE 70 → 96; diffusion 61 → 103. (nb 16, 18)
→ Smarter gap filling alone gave nothing (70 → 61–70). Adding the flag gained 26–42 patients every time: missing data carry information.

**④ Each hospital needs its own alarm setting.** Scores run lower in B, so the threshold from A fired less often there. Same forest on B: threshold from A → 76 warned, 12% false alarms; threshold re-set on B → 109 warned, 20% false alarms. (nb 20)
→ Without re-tuning, the model lost a third of its warnings in the new hospital. Moving between hospitals also cost 0.05–0.07 AUROC. (nb 08–09)

**⑤ A snooze makes alarms bearable.** Snooze: after an alarm, stay silent for that patient for 8 h. Alarms per 100 patient-days (patients with sepsis after hour 1): every hour 174 → 30 with snooze; two hours in a row 238 → 34 with snooze. (nb 21)
→ An 8-hour snooze cut alarms about six-fold and still warned the same patients (73 of 186; 83 with the two-hours-in-a-row rule).

## 5 What did the model learn?
We opened the model to check whether it reads the patient or the way care is recorded.
* **It watches the doctors, not only the patient.** Scrambling when and how often tests were done hurt far more than scrambling the results (AUROC drop 0.089 vs 0.036). Doctors order tests when they are worried, and the model learns that worry. (nb 05)
* **Time in the ICU was a trick.** Adding “hours since admission” almost doubled the score (utility 0.133 → 0.248), but only because long stays in this dataset are mostly sepsis stays: after hour 55 nearly every patient got an alarm. We removed it. (nb 02, 04)
* **Stale test results mislead.** Lactate is tested only every 1–2 days (every 29 h in A, 53 h in B), so between tests we copy the last result forward and the model often sees a value many hours old. With those copies, high lactate oddly looked protective (OR 0.84 per doubling). Once each value’s age is taken into account (plus ICU type and hour), higher lactate means higher risk (OR 1.14, 1.00–1.28), as doctors expect. (nb 19)
* **Who the model misses.** Missed patients get sepsis early (median ICU hour 20 vs 64.5), before much has been measured (lactate in 3% vs 48% of cases). 26 of the 42 patients already septic at admission were missed by every model. (nb 20, 22, 23)

## Conclusion
Routine ICU data can warn about half of sepsis patients 1–6 hours early. A simple forest that knows which tests were done beat complex deep models. The alarm setting must be re-tuned in each hospital, and a snooze keeps the alarm load bearable.

## Limitations
Retrospective: built and tested on past patient records, never used live; sepsis start is estimated from the challenge label; the data cannot fully rebuild the clinical definition; early cases with little data are often missed; we cannot tell whether earlier alarms change treatment.

## Next step
Run the model silently in another ICU: set its alarm on local data first, then count patients warned in time, missed early cases and alarms per day before any clinical use [14].

## References (only those cited in the notebooks)
1. Reyna MA et al. Early prediction of sepsis from clinical data: the PhysioNet/CinC Challenge 2019. Crit Care Med 2020;48:210–7. (nb 02b)
2. Singer M et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 2016;315:801–810. (nb 02b)
3. Rice TW et al. Comparison of the SpO2/FiO2 ratio and the PaO2/FiO2 ratio in patients with acute lung injury or ARDS. Chest 2007;132:410–417. (nb 02b)
4. Fayyad UM, Irani KB. Multi-interval discretization of continuous-valued attributes for classification learning. IJCAI 1993. (nb 08)
5. Yu et al. Computing in Cardiology 2019, paper CinC2019-067. (nb 14)
6. Kolmogorov–Arnold additive model (KAAM). arXiv:2509.16750, 2025. (nb 10)
7. Liu Z et al. KAN: Kolmogorov–Arnold networks. arXiv:2404.19756, 2024. (nb 17)
8. Horn M et al. Set functions for time series (SeFT). ICML 2020. (nb 22)
9. Shukla SN, Marlin BM. Multi-time attention networks for irregularly sampled time series. ICLR 2021. (nb 22)
10. Nazábal A et al. Handling incomplete heterogeneous data using VAEs (HI-VAE). Pattern Recognit 2020;107:107501. (nb 16)
11. Tashiro Y et al. CSDI: conditional score-based diffusion models for probabilistic time series imputation. NeurIPS 2021. (nb 18)
12. Desai A et al. TimeVAE: a variational auto-encoder for multivariate time series generation. arXiv:2111.08095, 2021. (nb 13)
13. Apellániz PA, Parras J, Zazo S. An improved tabular data generator with VAE-GMM integration. EUSIPCO 2024:1886–1890. (nb 13)
14. Vasey B et al. Reporting guideline for early-stage clinical evaluation of AI decision support: DECIDE-AI. Nat Med 2022;28:924–33. (nb 23)

Data: physionet.org/content/challenge-2019 (Goldberger AL et al., Circulation 2000;101:e215–e220).
