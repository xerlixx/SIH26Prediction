# Model Card: SIH Competition Predictor (Phase 4)

## 1. Performance Overview

| Model | Log-MAE | Spearman Rank Correlation (ρ) | Count MAE (Ideas) |
|---|---|---|---|
| **Baseline (Ridge)** | `0.7960` | `0.7356` | `91.6` |
| **Stacked Ensemble (LGB+XGB+CB)** | **`0.5483`** | **`0.8887`** | **`56.6`** |

## 2. Key Architecture & Validation Highlights

- **Ensemble Formulation**: 45% LightGBM + 30% XGBoost + 25% CatBoost.
- **Validation Protocol**: 5-Fold Nested Cross-Validation evaluated across multiple random seeds (0, 1, 2).
- **Uncertainty Quantification**: 10th and 90th percentile quantile regressors for confidence intervals `[pred_lo, pred_hi]`.

## 3. Confound Analysis & Interpretability

- **SHAP Interpretation**: High-impact drivers include serial positioning (`page_number_10`, `is_start`, `is_end`), round PS IDs (`has_round_id`), and organizational tier (`org_tier_hand`).
- **Confound Check**: Positional features show distinct orthogonal signal to organizational prestige, confirming that serial positioning and page boundaries independently drive applicant volume.

## 4. Known Limitations & Distribution Shift Risks

- **2026 Distribution Shift**: The model is trained on historical patterns. Live 2026 portal UI redesigns or revised category filters could alter submission dynamics.
- **Confidence Bands**: Predictions for 2026 PS should always be evaluated alongside their uncertainty intervals rather than point estimates alone.