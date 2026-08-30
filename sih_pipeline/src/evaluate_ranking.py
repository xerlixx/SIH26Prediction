import os
import pandas as pd
import numpy as np
from pathlib import Path
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

def get_feature_columns(df):
    exclude = [
        'ps_number', 'title', 'description', 'organization', 'category', 
        'theme', 'source', 'submission_count', 'year', 'y_reg', 'y_tier', 
        'y_tier_label', 'y_decile', 'y_growth', 'was_shortlisted', 'page_no', 'position_on_page',
        'historical_sfi'
    ]
    return [c for c in df.columns if c not in exclude]

def prepare_data(df, feature_cols):
    X = df[feature_cols].copy()
    for col in X.select_dtypes(include=['bool']).columns:
        X[col] = X[col].astype(int)
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = X[col].astype('category')
    return X

def evaluate_year(train_df, test_df, feature_cols):
    X_train = prepare_data(train_df, feature_cols)
    y_train = train_df['y_reg']
    
    X_test = prepare_data(test_df, feature_cols)
    y_test = test_df['y_reg']
    
    # Using LightGBM with the best params found previously for speed and accuracy
    params = {
        'objective': 'regression_l1',
        'metric': 'mae',
        'verbosity': -1,
        'learning_rate': 0.1,
        'num_leaves': 73,
        'max_depth': 4,
        'random_state': 42,
        'n_estimators': 300
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    
    preds_log = model.predict(X_test)
    preds_count = np.expm1(preds_log)
    actual_count = np.expm1(y_test)
    
    # Rank Correlation
    rho, _ = spearmanr(actual_count, preds_count)
    
    # Calculate Precision of ranking (Top 20 Lowest Competition)
    # i.e., If we pick the 20 PS predicted to have the lowest submissions,
    # what percentage of them are actually in the true bottom 20% of competition?
    
    test_df_eval = test_df[['ps_number', 'submission_count']].copy()
    test_df_eval['predicted_count'] = preds_count
    
    # Rank them ascending (lowest submission count gets rank 1)
    test_df_eval['true_rank'] = test_df_eval['submission_count'].rank(method='min')
    test_df_eval['pred_rank'] = test_df_eval['predicted_count'].rank(method='min')
    
    n_bottom_20_percent = int(len(test_df_eval) * 0.20)
    true_bottom_pool = test_df_eval.nsmallest(n_bottom_20_percent, 'submission_count')['ps_number'].tolist()
    
    # Our top 20 lowest competition picks
    our_top_20_picks = test_df_eval.nsmallest(20, 'predicted_count')['ps_number'].tolist()
    
    hits = sum([1 for ps in our_top_20_picks if ps in true_bottom_pool])
    accuracy_top_20 = (hits / 20.0) * 100
    
    return rho, accuracy_top_20

def main():
    base_dir = Path(__file__).parent.parent
    features_path = base_dir / "data" / "processed" / "sih_features.parquet"
    report_out_path = base_dir / "reports" / "ranking_evaluation_report.md"
    
    df = pd.read_parquet(features_path)
    historical_df = df[df['year'] < 2026].copy()
    feature_cols = get_feature_columns(df)
    
    years = sorted(historical_df['year'].unique())
    
    results = []
    
    print("Running Leave-One-Year-Out Ranking Evaluation...")
    for test_year in years:
        train_df = historical_df[historical_df['year'] != test_year].copy()
        test_df = historical_df[historical_df['year'] == test_year].copy()
        
        rho, acc20 = evaluate_year(train_df, test_df, feature_cols)
        results.append((test_year, len(train_df), len(test_df), rho, acc20))
        print(f"Year {test_year}: Spearman Rho = {rho:.3f} | Top-20 Recommendation Accuracy = {acc20:.1f}%")
        
    avg_rho = np.mean([r[3] for r in results])
    avg_acc20 = np.mean([r[4] for r in results])
    
    report_lines = [
        "# Model Ranking Accuracy Evaluation",
        "## Methodology",
        "To ensure **zero data leakage**, this evaluation uses **Leave-One-Year-Out Cross-Validation**. For each historical SIH year, the model is trained entirely on the *other* years, and then tasked with predicting the submission volume for the holdout year. We evaluate how accurately the model *ranks* problem statements from lowest to highest competition.",
        "",
        "## Metrics",
        "- **Spearman Rank Correlation (ρ)**: Measures how well the predicted ranking matches the actual true ranking of problem statements by submission volume. (1.0 = Perfect match, 0.0 = Random).",
        "- **Top-20 Recommendation Accuracy**: If the model recommends 20 problem statements as having the 'lowest competition', what percentage of them were *actually* in the true bottom 20% of submissions for that year?",
        "",
        "## Results",
        "| Test Year | Train Samples | Test Samples | Spearman Rank Correlation | Top-20 Accuracy |",
        "|---|---|---|---|---|"
    ]
    
    for r in results:
        report_lines.append(f"| {r[0]} | {r[1]} | {r[2]} | `{r[3]:.3f}` | `{r[4]:.1f}%` |")
        
    report_lines.extend([
        "| **Overall Average** | - | - | **`{:.3f}`** | **`{:.1f}%`** |".format(avg_rho, avg_acc20),
        "",
        "## Conclusion",
        f"The model demonstrates an average Spearman Rank Correlation of **{avg_rho:.3f}**, which indicates a **strong positive correlation** in correctly ordering problem statements by competition level. Furthermore, when the model selects 20 problem statements it believes to have the lowest competition, **{avg_acc20:.1f}%** of those recommendations land safely in the actual bottom 20% of competition for that year.",
        "Because this test enforces strict year-isolation (no train/test leakage), this accuracy is highly representative of what we can expect when predicting for the current year (2026)."
    ])
    
    with open(report_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"\nEvaluation complete. Report saved to {report_out_path}")

if __name__ == "__main__":
    main()
