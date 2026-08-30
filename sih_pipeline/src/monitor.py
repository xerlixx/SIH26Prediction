import os
import yaml
from pathlib import Path
import pandas as pd
import numpy as np
import datetime

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def generate_daily_report(top_picks_df, config, output_path):
    print("Generating Live Monitoring Report (Phase 7)...")
    
    monitoring_cfg = config.get('monitoring', {})
    safe_thresh = monitoring_cfg.get('safe_threshold', 150)
    danger_thresh = monitoring_cfg.get('danger_threshold', 300)
    
    report_lines = [
        f"# SIH 2026 Daily Monitoring Report",
        f"**Generated on:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n",
        "| Rank | PS Number | Target Organization | Predicted Final Count | Status Heuristic |",
        "|---|---|---|---|---|"
    ]
    
    for _, row in top_picks_df.iterrows():
        n_hat = row['predicted_n']
        
        if n_hat < safe_thresh:
            status = "🟢 Still Safe"
        elif n_hat < danger_thresh:
            status = "🟡 Filling Fast"
        else:
            status = "🔴 Consider a Different Pick"
            
        report_lines.append(f"| `#{row['rank']}` | **`{row['ps_number']}`** | {row['organization']} | `{int(n_hat)}` | {status} |")
        
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"Monitoring report saved to {output_path}")

def main():
    base_dir = Path(__file__).parent.parent
    config_path = base_dir / "config.yaml"
    top_picks_path = base_dir / "reports" / "top_recommendations.csv"
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    report_out_path = base_dir / "reports" / f"monitoring_{today_str}.md"
    
    if not top_picks_path.exists():
        raise FileNotFoundError(f"{top_picks_path} missing. Please run rank.py first.")
        
    config = load_config(config_path)
    df = pd.read_csv(top_picks_path)
    
    generate_daily_report(df, config, report_out_path)
    print("Phase 7 Execution Complete.")

if __name__ == "__main__":
    main()
