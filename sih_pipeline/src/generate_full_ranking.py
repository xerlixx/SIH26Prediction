import pandas as pd
from pathlib import Path
import datetime

def main():
    base_dir = Path(r"c:\Users\abhyudaya\SIH2026\sih_pipeline")
    csv_path = base_dir / "reports" / "top_recommendations.csv"
    
    df = pd.read_csv(csv_path)
    
    # Sort by predicted submission count (lowest to highest)
    df = df.sort_values(by='predicted_n', ascending=True).reset_index(drop=True)
    
    # Add a formal rank column based on submission count
    df['sub_rank'] = df.index + 1
    
    report_lines = [
        "# SIH 2026 Complete Prediction Ranking",
        f"**Generated on:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n",
        "Below is the complete list of all 167 active software problem statements for SIH 2026.",
        "They are **ranked from lowest predicted submissions to highest predicted submissions**.\n",
        "| Rank (Submissions) | PS Number | Target Organization | Title Snippet | Predicted Submissions | 90% Confidence Interval | SFI Score |",
        "|---|---|---|---|---|---|---|"
    ]
    
    for _, row in df.iterrows():
        # Truncate title for neatness
        title = str(row['title'])
        if len(title) > 50:
            title = title[:47] + "..."
            
        ci = f"[{int(row['pred_lo'])} - {int(row['pred_hi'])}]"
        pred_n = int(row['predicted_n'])
        sfi = f"{row['strategic_fit_index']:.2f}"
        
        report_lines.append(f"| `{row['sub_rank']}` | **`{row['ps_number']}`** | {row['organization']} | {title} | **`{pred_n}`** | `{ci}` | `{sfi}` |")
        
    out_path = Path(r"C:\Users\abhyudaya\.gemini\antigravity-ide\brain\df35adfc-086d-49f2-b017-93e1a14f83f2\full_2026_ranking.md")
    
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"Full ranking report generated at {out_path}")

if __name__ == "__main__":
    main()
