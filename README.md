# Predicting Auto Insurance Quote Conversion

**Travelers University Modeling Competition 2026** · Team High Five, University of Connecticut

Which auto insurance quotes will turn into policies? We built a model that ranks quotes by their chance to bind, so a sales team knows who to follow up with first.

| Result | Value |
|---|---|
| Final leaderboard AUC | **0.730** |
| Cross-validated AUC (95% CI) | 0.716 (0.707–0.726) |
| Bind rate in the top 10% of scores | 30.4%, **2.7×** the 11.2% average |
| Share of all binders in the top 30% | **57%** |
| Bind rate in the bottom 30% | 3.6% |

> **Data:** the competition data belongs to Travelers and is not included in this repository.

![Lift by score decile](outputs/deck/lift.png)

## Approach (SEMMA)

1. **Sample:** pooled the training and validation sets and judged every change on repeated stratified 5-fold CV (3 repeats), with the same folds for every comparison. The leaderboard was used only as a final check.
2. **Explore:** profiled the policy, driver and vehicle tables, and looked for signal in the residuals of earlier models.
3. **Modify:** aggregated drivers and vehicles to one row per quote and engineered features:
   - household shape (fewer vehicles than drivers, driver age 35–50)
   - quote-year interactions, because several effects changed between 2016 and 2017
   - an expected premium for each risk, cross-fitted with no target
   - smoothed, out-of-fold target encoding for ZIP3, vehicle make and carrier × year
4. **Model:** screened a decision tree, logistic regression, spline logit, random forest, LightGBM, XGBoost and CatBoost. The final model is an equal-weight blend of **LightGBM, XGBoost, CatBoost and a compact logistic GLM**.
5. **Assess:** checked out-of-fold AUC, lift and calibration (within 1.5 points in every decile), performance by segment, and a shuffled-label test (AUC ≈ 0.50, so the pipeline does not leak).

Fields left out on purpose: `POLICY_ID` (assigned in state blocks), `CALL_NOTE` (training set only) and `DAYS_TO_FOLLOWUP` (no lift, and possibly recorded after the quote).

## What drives conversion

![Top drivers (SHAP)](outputs/deck/shap.png)

- Household shape matters more than price or channel. Households with a driver age of 35–50 and a vehicle for every driver bind most often.
- Effects shift over time: discounts and home bundling lifted binding only in 2016, and education share mattered only from 2017.
- A higher premium and higher catastrophe risk lower the chance to bind.

## Repository layout

| Path | Contents |
|---|---|
| `src/features.py` | Builds the policy-level table: aggregation, features, price gap, target encoding |
| `src/config.py` | Final feature lists |
| `src/cvlab.py` | Shared cross-validation harness |
| `src/members.py` | The four model members and their settings |
| `src/final3.py` | Final model: fits on train + validate and writes the submission |
| `src/report.py` | Charts and numbers for the presentation |
| `src/explore*.py`, `probe*.py`, `ablation*.py`, `round*.py`, `tune*.py`, `blend*.py` | Earlier exploration, feature tests, tuning and blend experiments |
| `outputs/params_v*.json` | Tuned hyperparameters |
| `outputs/deck/` | Presentation charts |

## Running it

Put the competition data in `2026-travelers-umc/` (the paths are listed in `src/features.py`), then:

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
PYTHONPATH=src python src/final3.py
```

## Team

High Five, University of Connecticut: *add team member names here*
