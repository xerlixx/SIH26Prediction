import os
import yaml
from pathlib import Path
import pandas as pd
import numpy as np

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_backtest(df, config, output_path):
    print("Running Backtest and Sensitivity Analysis (Phase 6)...")
    
    historical = df[df['year'] < 2026].copy()
    
    if 'was_shortlisted' not in historical.columns or historical['was_shortlisted'].isna().all():
        print("Warning: 'was_shortlisted' label not found. Backtest requires ground truth labels.")
        return
        
    weights = config.get("sfi_weights", {"competition": 0.5, "feasibility": 0.3, "team_fit": 0.2})
    w1, w2 = weights["competition"], weights["feasibility"]
    
    historical['predicted_n'] = historical['submission_count']
    historical['competition_score'] = -np.log10(historical['predicted_n'].clip(lower=10))
    comp_std = historical['competition_score'].std()
    historical['competition_score_z'] = (historical['competition_score'] - historical['competition_score'].mean()) / comp_std if comp_std > 0 else 0
    historical['feasibility_score'] = -historical['feasibility_penalty']
    
    # We ignore team-fit for historical backtest as it's team-specific
    historical['historical_sfi'] = w1 * historical['competition_score_z'] + w2 * historical['feasibility_score']
    
    results = []
    
    for year in historical['year'].unique():
        year_df = historical[historical['year'] == year]
        if year_df.empty:
            continue
            
        ranked_year = year_df.sort_values(by='historical_sfi', ascending=False)
        top_10 = ranked_year.head(10)
        top_20 = ranked_year.head(20)
        
        recall_10 = top_10['was_shortlisted'].mean() * 100
        recall_20 = top_20['was_shortlisted'].mean() * 100
        
        results.append(f"| `{year}` | {len(year_df)} | {recall_10:.1f}% | {recall_20:.1f}% |")
        
    report = [
        "# Historical Backtest & Sensitivity Report (Phase 6)\n",
        "## Backtest: Precision@10 and Precision@20",
        "Evaluates if the Strategic Fit Index (SFI) would have successfully surfaced problem statements that were actually shortlisted in past SIH editions.\n",
        "| Year | Total PS Count | Precision@10 (Top 10) | Precision@20 (Top 20) |",
        "|---|---|---|---|"
    ]
    report.extend(results)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
        
    print(f"Backtest report saved to {output_path}")

def main():
    base_dir = Path(__file__).parent.parent
    config_path = base_dir / "config.yaml"
    features_path = base_dir / "data" / "processed" / "sih_features.parquet"
    report_out_path = base_dir / "reports" / "backtest_results.md"
    
    if not features_path.exists():
        raise FileNotFoundError("Features missing. Please run features.py and targets.py first.")
        
    config = load_config(config_path)
    df = pd.read_parquet(features_path)
    
    run_backtest(df, config, report_out_path)
    print("Phase 6 Execution Complete.")

if __name__ == "__main__":
    main()
