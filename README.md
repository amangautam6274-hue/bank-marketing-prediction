# Bank Marketing: Term Deposit Prediction
**Live demo:** https://amangautam6274-hue-bank-marketing-prediction-app-bhwbhk.streamlit.app
Predicting which bank clients will open a term deposit (a fixed deposit) after a phone marketing call, so the bank can call fewer, better-chosen people.

**Final result (held-out test set):** PR-AUC `0.496` | Recall `0.64` | Precision `0.44` | **₹7.74 lakh profit** versus a **₹6.15 lakh loss** from calling everyone.

---

## Problem

A Portuguese bank ran phone campaigns to sell term deposits. Every call costs staff time, and only about 11% of clients say yes. The goal is to rank clients by how likely they are to subscribe and pick a cut-off that maximizes profit.

* **Type:** Binary classification (target `y`: `yes`/`no`)
* **Main metric:** PR-AUC, because the `yes` class is rare and accuracy is misleading (see below)

---

## Data

UCI Bank Marketing dataset (`bank-additional-full.csv`):
* **41,188 rows, 21 columns** $\rightarrow$ **41,176 rows** after removing 12 duplicate rows
* **Class balance:** `11.27%` yes, `88.73%` no
* **Timeframe:** Calls from May 2008 to November 2010, covering the 2008 financial crisis. Rows are in date order; there is no year column.

---

## Key EDA Findings

1. **`duration` (call length) was dropped as leakage.** It is only known after the call ends, so it cannot be used to decide whom to call. `yes` calls had a median of 449s against 164s for `no` calls. Keeping it inflates ROC-AUC to about `0.93` with a model that is useless in practice.
2. **Accuracy is misleading.** Predicting `"no"` for everyone gives `88.7%` accuracy but `0%` recall.
3. **`poutcome = success` is the strongest client signal:** 65% of those clients said yes, against 9% for clients never contacted before. However, it covers only 3% of clients.
4. **Economic columns mostly describe when the call was made.** `euribor3m` fell from about 5% to below 1% after the crash. Yes-rate: `45.7%` when it was below 1, versus `4.8%` when it was above 4.5. `month` behaves the same way: months with few calls (`mar`, `sep`, `oct`, `dec`) had yes-rates of 44–50%, while `may` had 6%.
5. **Hidden missing values:** `"unknown"` appears in 6 columns; `pdays = 999` is a placeholder rather than a number of days, and 4,110 rows have `999` even though the client was contacted before; `default = yes` appears only 3 times.
6. **Near-duplicate features:** `emp.var.rate`, `euribor3m`, and `nr.employed` have correlations of `0.91–0.97` with each other. Only `euribor3m` was kept.
7. **`age` has a U-shape:** `yes` is more common under 30 and over 60. Its linear correlation with `y` is only `0.03`, which shows that correlation misses non-linear patterns.

---

## Preprocessing

| Decision | Reason |
| :--- | :--- |
| Drop `duration` | Target leakage |
| Drop `housing`, `loan` | Yes-rates within ~1 percentage point of the average; carry almost no signal |
| Drop `emp.var.rate`, `nr.employed` | Near-duplicates of `euribor3m` |
| `default` $\rightarrow$ `default_unknown` flag | `"unknown"` (`5.2%` yes) vs `"no"` (`12.9%` yes) is the real signal |
| `pdays` $\rightarrow$ `pdays_known` and `contacted_before` (`previous > 0`) | `999` is a placeholder code |
| Merge `education = illiterate` (18 rows) into `basic.4y` | Too few rows to learn from |
| `log1p(campaign)` | Long right tail (1–56 calls) |
| Age in bins (`<30`, `30-60`, `60+`), for logistic regression only | Captures U-shaped relationship |
| One-hot encoding and scaling inside a `Pipeline` | Fitted on training data only to prevent train/test leakage |

* **Split:** 80/20, stratified, `random_state=42`. Duplicates were removed before splitting.

---

## Models (5-fold Stratified CV on Training Set)

| Model | CV PR-AUC | Notes |
| :--- | :---: | :--- |
| Baseline (always `"no"`) | 0.113 | Equal to the `yes`-rate |
| Logistic regression | 0.444 | — |
| Decision tree (`max_depth=8`) | 0.430 | Unlimited depth overfits: train `0.99` vs CV `0.19` |
| Random forest (`min_samples_leaf=20`) | 0.466 | `min_samples_leaf=1` overfits: train `0.99` vs CV `0.39` |
| **Gradient boosting (`HistGradientBoosting`)** | **0.471** | **Chosen model** |

**Notes:**
* `class_weight="balanced"` raised recall at the 0.5 threshold (from ~`0.25` to `0.62`) but did not change PR-AUC. It shifts probabilities upward without improving ranking, so models were compared by PR-AUC and the decision threshold was chosen separately.
* All four models land between `0.44` and `0.47`, suggesting that the available features—rather than the choice of algorithm—limit performance.

---

## Choosing the Threshold by Profit

**Assumptions:** A sign-up is worth **₹2,000** and a call costs **₹300**. The threshold was chosen using out-of-fold predictions on the training set (the test set was not touched).

A call is worth making when $\text{probability} \times 2000 > \text{cost}$, so the break-even probability is $\frac{\text{cost}}{2000}$ (`15%` at ₹300).

| Call Cost | Best Threshold | Profit (Training, Out-of-Fold) | Calling Everyone |
| :--- | :---: | :---: | :---: |
| ₹50 | 0.02 | ₹57.8 lakh | ₹57.8 lakh (model adds almost nothing) |
| **₹300** | **0.15** | **₹28.6 lakh** | **-₹24.6 lakh** |
| ₹500 | 0.20 | ₹18.4 lakh | -₹90.5 lakh |

When calls are cheap, calling almost everyone is best. The model provides high value when calls are expensive.

---

## Final Test Result (Evaluated Once)

Gradient boosting trained on the full training set, `threshold = 0.15`, ₹300 per call:

| Metric | Value |
| :--- | :--- |
| **PR-AUC** | `0.496` |
| **Recall** | `0.637` |
| **Precision** | `0.435` (vs `0.113` for random calling) |
| **Calls** | `1,360` of `8,236` clients (`17%`) |
| **Profit** | **₹7,74,000** vs **-₹6,14,800** calling everyone |

---

## Error Analysis: Who the Model Misses

Comparing the `yes` clients the model missed with the ones it caught (training out-of-fold predictions):

| Characteristic | Missed `yes` Clients | Caught `yes` Clients |
| :--- | :---: | :---: |
| Never contacted before | 91% | 52% |
| Previous campaign was a success | 0% | 32% |
| Called in May | 36% | 8% |
| Median `euribor3m` | 4.86 (pre-crash) | 0.88 (post-crash) |

The missed clients are first-time contacts called in busy pre-crash months—a period when only about 5% of clients said yes. On every available feature, they look identical to the clients who said no.

---

## Limitations

* **The model mostly learns when a call happened, not who the client is.** The top random-forest features were `euribor3m`, `cons.conf.idx`, and `cons.price.idx`.
* **The random split mixes 2008 and 2010 calls.** A future campaign in different economic conditions would likely score lower.
* **Limited client financial visibility:** It cannot easily recognize interested first-time clients because the dataset contains almost no information about a client's finances.
* **Cost sensitivity:** The profit figures depend directly on the assumed ₹300 cost and ₹2,000 return values.

---

## Next Steps

* **Time-based split:** Train on earlier rows and test on later ones to measure how much performance depends on the macroeconomic time period.
* **Permutation importance or SHAP:** Use model-agnostic explanations for more reliable feature importance than built-in impurity scores.
* **Feature pruning:** Recheck weak features (`education`, `marital`, `day_of_week`) and drop any that do not improve CV performance.
* **Enrich client data:** Add client-level financial features (e.g., account balance or income) if such data becomes available.

---

## Repository Structure

```text
bank-marketing/
├── data/
│   └── bank-additional-full.csv       # From UCI Machine Learning Repository
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_preprocessing_baseline.ipynb
├── Bank Marketing Project Notes.pdf
└── README.md
```

---

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
2. Download `bank-additional-full.csv` from the UCI Machine Learning Repository into `data/`.
3. Run the notebooks in order (`01_eda.ipynb` followed by `02_preprocessing_baseline.ipynb`). Note that the CSV uses semicolons as delimiters: `pd.read_csv(path, sep=";")`.

**Tools:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn
