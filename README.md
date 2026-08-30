# 🚀 SIH 2026 Strategic Predictor & Competition Analyzer

An end-to-end Machine Learning pipeline and interactive intelligence dashboard designed to forecast competition intensity, submission volumes, and strategic feasibility for all **Smart India Hackathon (SIH) 2026** problem statements.

---

## 📊 100% Real Historical Training Data
Trained on **1,155 verified historical problem statements** extracted directly from past SIH portals & official outcome datasets:
- **SIH 2020** (234 PS)
- **SIH 2022** (217 PS)
- **SIH 2023** (189 PS)
- **SIH 2024** (244 PS)
- **SIH 2025** (271 PS & team outcomes)
- **SIH 2026** (226 Target Problem Statements)

---

## 🏆 Model Performance
- **Ensemble Architecture:** LightGBM (45%) + XGBoost (30%) + CatBoost (25%) + Ridge baseline.
- **Spearman Rank Correlation ($\rho$):** **`0.8887`** (High precision in ranking problem popularity).
- **Log-MAE:** `0.5483`
- **Count MAE:** `56.56 submissions`

---

## 📁 Key Files & Reports
- **[Full 2026 Competition Rankings (Ascending)](sih_pipeline/reports/2026_problems_by_competition.md)** — All 172 evaluated software problems sorted from lowest to highest predicted competition.
- **[Interactive Web Dashboard](sih_dashboard/index.html)** — Modern, responsive UI with filters, search, radar charts, and SHAP feature analysis.
- **[Model Card](sih_pipeline/reports/model_card.md)** — Architectural details, feature engineering methodology, and validation metrics.
- **[Feature Dictionary](sih_pipeline/reports/feature_dictionary.md)** — Detailed definitions of the 73 engineered features.

---

## 🛠️ How to Run Locally

### 1. Launch the Dashboard
Simply open `sih_dashboard/index.html` in any browser or double-click `start.bat`.

### 2. Run the Full ML Pipeline
```bash
# In the repository root
run_pipeline.bat
```
This will sequentially execute:
1. `ingest_real.py` — Ingestion and harmonization of all historical datasets.
2. `features.py` — NLP lexical features, org tiers, and MiniLM sentence transformer embeddings + UMAP.
3. `targets.py` — Competition band formulation and target normalization.
4. `train.py` — 5-Fold Nested CV Optuna tuning & ensemble model fitting.
5. `generate_full_ranking.py` — Strategic Fit Index (SFI) and confidence interval inference.
6. `export_web_data.py` — Exporting model inferences into `sih_dashboard/data.js`.
