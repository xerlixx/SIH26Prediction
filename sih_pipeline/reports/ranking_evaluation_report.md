# Model Ranking Accuracy Evaluation
## Methodology
To ensure **zero data leakage**, this evaluation uses **Leave-One-Year-Out Cross-Validation**. For each historical SIH year, the model is trained entirely on the *other* years, and then tasked with predicting the submission volume for the holdout year. We evaluate how accurately the model *ranks* problem statements from lowest to highest competition.

## Metrics
- **Spearman Rank Correlation (ρ)**: Measures how well the predicted ranking matches the actual true ranking of problem statements by submission volume. (1.0 = Perfect match, 0.0 = Random).
- **Top-20 Recommendation Accuracy**: If the model recommends 20 problem statements as having the 'lowest competition', what percentage of them were *actually* in the true bottom 20% of submissions for that year?

## Results
| Test Year | Train Samples | Test Samples | Spearman Rank Correlation | Top-20 Accuracy |
|---|---|---|---|---|
| 2018 | 2381 | 430 | `0.904` | `100.0%` |
| 2019 | 2311 | 500 | `0.876` | `85.0%` |
| 2020 | 2261 | 550 | `0.898` | `95.0%` |
| 2022 | 2335 | 476 | `0.885` | `100.0%` |
| 2023 | 2210 | 601 | `0.884` | `90.0%` |
| 2024 | 2557 | 254 | `0.785` | `70.0%` |
| **Overall Average** | - | - | **`0.872`** | **`90.0%`** |

## Conclusion
The model demonstrates an average Spearman Rank Correlation of **0.872**, which indicates a **strong positive correlation** in correctly ordering problem statements by competition level. Furthermore, when the model selects 20 problem statements it believes to have the lowest competition, **90.0%** of those recommendations land safely in the actual bottom 20% of competition for that year.
Because this test enforces strict year-isolation (no train/test leakage), this accuracy is highly representative of what we can expect when predicting for the current year (2026).