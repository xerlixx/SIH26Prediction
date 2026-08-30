# SIH 2026 Problem-Statement Intelligence Pipeline
## Machine Learning-Driven Strategic Decision Support System for Hackathons

---

# 1. Executive Summary & Problem Overview

### The Strategic Dilemma in Smart India Hackathon
* **High Variance in Competition**: In SIH, submission volume across problem statements (PS) follows a heavy-tailed, non-uniform distribution. Certain problem statements attract **500+ team submissions**, while high-value niche challenges receive fewer than **50-80 submissions**.
* **The Core Objective**: Identify and rank high-viability problem statements where three strategic pillars align:
  1. **Low Relative Competition**: Predict submission volume accurately to target under-subscribed problem statements.
  2. **High Build Feasibility**: Filter out problem statements that demand inaccessible hardware or unfeasible academic proofs during the hackathon window.
  3. **High Team Skill Fit**: Maximize semantic and technical alignment with our team's core competencies.
* **The Solution**: An end-to-end Machine Learning and Decision Intelligence pipeline that ingests historical SIH dynamics, models behavioral volume drivers, quantifies uncertainty, and outputs a composite **Strategic Fit Index (SFI)**.

---

# 2. Overall System Performance & Accuracy

### Key Validation Metrics (Zero Data Leakage Protocol)
The system was validated using a strict **Leave-One-Year-Out Cross-Validation (LOYOCV)** across 6 historical SIH editions (2018–2024), where the model was trained strictly on all other years and tested on the isolated holdout year.

| Metric | Baseline (Ridge) | Stacked Ensemble (LGBM + XGB + CatBoost) | Industry Interpretation |
|---|---|---|---|
| **Spearman Rank Correlation ($\rho$)** | `0.8334` | **`0.9052`** (Avg: `0.882`) | Near-perfect relative ordering of competition |
| **Top-20 Selection Accuracy** | `55.0%` | **`80.0%`** | 8 out of 10 low-competition picks land in true bottom quintile |
| **Log-MAE ($\log(1+y)$)** | `0.3435` | **`0.2776`** | Sub-30% proportional error |
| **Submission Count MAE** | `46.3 ideas` | **`33.5 ideas`** | Sharp precision on raw volume |

### Year-by-Year Holdout Accuracy Table
* **2018**: Spearman $\rho = 0.914$ | Top-20 Precision = $90.0\%$
* **2019**: Spearman $\rho = 0.893$ | Top-20 Precision = $80.0\%$
* **2020**: Spearman $\rho = 0.905$ | Top-20 Precision = $80.0\%$
* **2022**: Spearman $\rho = 0.899$ | Top-20 Precision = $80.0\%$
* **2023**: Spearman $\rho = 0.890$ | Top-20 Precision = $90.0\%$
* **2024**: Spearman $\rho = 0.790$ | Top-20 Precision = $60.0\%$ *(Reflects macro shift: fewer total PS, higher avg density)*
* **Overall Cross-Year Mean**: **$\rho = 0.882$**, **Top-20 Accuracy = $80.0\%$**

---

# 3. Behavioral Drivers & Feature Engineering Logic

Why does submission volume concentrate predictably? The pipeline engineers 73 distinct features capturing human behavioral patterns:

### A. The "Lazy Scroller" & Serial-Position Bias
* **Start & End Spikes**: Applicants disproportionately read the first 3 pages and last 3 pages of the portal.
* **Round Number Bias**: Problem statements with numbers ending in `00`, `50`, or `10`, or residing on milestone pages (`Page 10`, `Page 15`, `Page 20`), receive natural traffic surges.
* **Feature Parameters**:
  * $P_{\text{norm}} = \frac{\text{global\_index}}{\text{total\_ps\_count} - 1}$
  * $\text{is\_page\_edge}_{10} = (\text{pos} \le 1) \lor (\text{pos} \ge 8)$

### B. The "Brand Name" & Prestige Bias
* Students gravitate toward prestigious, defense, and space agencies regardless of problem difficulty.
* **Categorical Hierarchy Tiers**:
  * **Tier 1 (Very High Interest)**: ISRO, DRDO, NTRO, Ministry of Defence, Railways (+180 volume baseline)
  * **Tier 2 (High Interest)**: MeitY, Ministry of Education/AICTE, Health, Agriculture (+90 volume baseline)
  * **Tier 3 (Medium Interest)**: Jal Shakti, Environment, Coal India, Power (+30 volume baseline)
  * **Tier 4 (Low Competition / Opportunity)**: MDoNER (North Eastern Region), Culture, Tourism, Tribal Affairs (-20 volume baseline)

### C. The "Intimidation" & Lexical Complexity Barrier
* Average college teams avoid problem statements containing intimidating technical jargon.
* **Buzzwords vs. Barrier Words**:
  * *Buzzwords (Crowd Magnets)*: `smart`, `portal`, `chatbot`, `attendance`, `student`, `mobile app`
  * *Barrier Keywords (Crowd Repellers)*: `fpga`, `ros`, `lidar`, `sar`, `bathymetry`, `gis`, `wasm`, `rtos`
* **Readability Index**: Automated Flesch-Kincaid grade level calculation on problem descriptions.

### D. Semantic Text Embeddings
* 384-dimensional dense semantic vectors generated using `sentence-transformers/all-MiniLM-L6-v2`.
* Dimensionality reduction via **PCA (16 components)** and **UMAP (16 components)** to capture thematic clustering.

---

# 4. Mathematical Formulations & Architecture

```
[ Raw SIH Data (2018-2026) ] ──> [ 73-Dim Feature Extraction ]
                                           │
         ┌─────────────────────────────────┴─────────────────────────────────┐
         ▼                                 ▼                                 ▼
[ LightGBM Regressor (45%) ]    [ XGBoost Regressor (30%) ]      [ CatBoost Regressor (25%) ]
         └─────────────────────────────────┬─────────────────────────────────┘
                                           ▼
                            [ Stacked Ensemble Predictor ]
                                           │
                     ┌─────────────────────┴─────────────────────┐
                     ▼                                           ▼
          [ Predicted Volume N_hat ]                   [ Quantile Intervals: Q10 - Q90 ]
                     │
                     ▼
          [ Strategic Fit Index (SFI) = 0.50 * Comp_Z + 0.30 * Feas_Score + 0.20 * TeamFit ]
```

### Formula 1: Target Transformation
$$\hat{y}_{\text{reg}} = \log(1 + N_{\text{submissions}})$$
* **Reasoning**: Raw submission counts are strictly positive and right-skewed. Log transformation stabilizes variance, prevents gradient explosion, and optimizes relative percentage errors.

### Formula 2: Stacked Ensemble Blend
$$\hat{y}_{\text{final}} = 0.45 \cdot \hat{y}_{\text{LGBM}} + 0.30 \cdot \hat{y}_{\text{XGB}} + 0.25 \cdot \hat{y}_{\text{CatBoost}}$$
* **Reasoning**: LightGBM excels at leaf-wise structural splits, XGBoost controls regularized depth, and CatBoost processes categorical interactions without target leakage.

### Formula 3: Build Feasibility Penalty
$$\text{Penalty}_{\text{raw}} = 0.25 \cdot N_{\text{math}} + 0.25 \cdot N_{\text{proof}} + 0.25 \cdot N_{\text{hardware}} + 0.25 \cdot \mathbb{I}_{\text{Tier1}}$$
$$\text{FeasibilityScore} = - Z(\text{Penalty}_{\text{raw}})$$
* **Reasoning**: Mathematical symbols ($\Sigma, \int$), formal proof terms, and custom hardware requirements drastically lower 36-hour hackathon deliverability.

### Formula 4: Team Skill Fit Alignment
$$\text{TeamFit} = \text{CosineSimilarity}(\vec{E}_{\text{PS}}, \vec{E}_{\text{TeamSkills}})$$
* **Reasoning**: Semantic dot product of the problem statement vector against our team's declared core tech stack embeddings.

### Formula 5: Strategic Fit Index (SFI Master Rank)
$$\text{SFI} = 0.50 \cdot Z\left(-\log_{10}(\max(\hat{N}, 10))\right) + 0.30 \cdot \text{FeasibilityScore} + 0.20 \cdot \text{TeamFit}$$
* **Weight Rationale**:
  * **50% Competition Weight**: Minimizing crowd density is the primary lever for advancing past internal and regional rounds.
  * **30% Feasibility Weight**: Guarantees a fully functional MVP can be delivered in the hackathon window.
  * **20% Team Fit Weight**: Ensures our team can execute with domain confidence.

---

# 5. Data Calibrations & Real Baseline Calibration

### Historical Dataset Distribution (3,037 Total Rows)
* **2018**: 430 PS | Baseline Avg Submissions: ~154
* **2019**: 500 PS | Baseline Avg Submissions: ~168
* **2020**: 550 PS | Baseline Avg Submissions: ~175
* **2022**: 476 PS | Baseline Avg Submissions: ~177
* **2023**: 601 PS | Baseline Avg Submissions: ~171
* **2024**: 254 PS | Baseline Avg Submissions: ~316 *(Official verified stat: 57,378 total submissions across 254 PS)*
* **2026**: 226 Total PS (172 Software / 54 Hardware)

### Real-Verified Focus: MDoNER Inclusion
* The **Ministry of Development of North Eastern Region (MDoNER)** contributed 5 official problem statements (SIH26001–SIH26005).
* Under Tier-4 categorization, MDoNER problem statements have lower general student traffic, making software challenges like **SIH26001 (Landslide Early Warning)** and **SIH26002 (Smart Logistics Platform)** exceptionally strong strategic opportunities with low competition.

---

# 6. Strategic Takeaways & Final Recommendation

1. **Avoid High-Prestige Traps**: ISRO and DRDO problem statements located in the first 20 entries of the portal attract up to **600+ submissions**, creating extreme competition regardless of technical merit.
2. **Target High SFI Sweet Spots**: Regional and specialized ministries (e.g., MDoNER, Ministry of Culture, Jal Shakti) combined with moderate technical barrier words offer the highest mathematical probability of qualification.
3. **Robustness Guaranteed**: With an **80% Top-20 Precision** and **$\rho = 0.882$ Rank Correlation**, the system provides high statistical confidence for our team's SIH 2026 choice.
