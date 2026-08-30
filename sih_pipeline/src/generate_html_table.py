import os
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path(__file__).parent.parent
    csv_path = base_dir / "reports" / "top_recommendations.csv"
    html_path = base_dir / "reports" / "full_2026_ranking.html"
    
    if not csv_path.exists():
        print("CSV not found.")
        return
        
    df = pd.read_csv(csv_path)
    
    # Format the dataframe for display
    display_df = pd.DataFrame()
    display_df['Rank (Lowest Competition)'] = df['rank']
    display_df['PS Number'] = df['ps_number']
    display_df['Organization'] = df['organization']
    display_df['Theme'] = df['theme']
    display_df['Category'] = df['category']
    display_df['Predicted Submissions'] = df['predicted_n'].round().astype('Int64')
    
    # Format confidence interval
    def format_ci(row):
        return f"[{int(round(row['pred_lo']))} - {int(round(row['pred_hi']))}]"
    
    display_df['90% Confidence Interval'] = df.apply(format_ci, axis=1)
    display_df['Strategic Fit (SFI)'] = df['strategic_fit_index'].round(2)
    
    # Generate HTML with DataTables for easy sorting/searching
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>SIH 2026 Complete Prediction Ranking</title>
        <link rel="stylesheet" type="text/css" href="https://cdn.datatables.net/1.13.6/css/jquery.dataTables.min.css">
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; padding: 20px; background-color: #f8f9fa; color: #333; }}
            h1 {{ color: #2c3e50; }}
            .container {{ background: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
            table.dataTable {{ border-collapse: collapse !important; width: 100% !important; }}
            table.dataTable thead th {{ background-color: #34495e; color: white; padding: 12px; }}
            table.dataTable tbody td {{ padding: 10px; border-bottom: 1px solid #eee; }}
            table.dataTable tbody tr:hover {{ background-color: #f1f4f8; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>SIH 2026 Complete Prediction Ranking</h1>
            <p>Below is the complete list of all active problem statements for SIH 2026, ranked from lowest predicted submissions to highest.</p>
            {display_df.to_html(index=False, table_id="rankingTable", classes="display")}
        </div>
        
        <script src="https://code.jquery.com/jquery-3.7.0.min.js"></script>
        <script src="https://cdn.datatables.net/1.13.6/js/jquery.dataTables.min.js"></script>
        <script>
            $(document).ready(function() {{
                $('#rankingTable').DataTable({{
                    "pageLength": 50,
                    "order": [[ 0, "asc" ]]
                }});
            }});
        </script>
    </body>
    </html>
    """
    
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"Generated standalone HTML table at {html_path}")

if __name__ == "__main__":
    main()
