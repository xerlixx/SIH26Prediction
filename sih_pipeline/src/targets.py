import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def build_targets(df):
    """
    Phase 3: Target Formulation with Granular / Multi-Tier System
    """
    print("Formulating Targets (Phase 3)...")
    df = df.copy()
    
    # 1. Primary Continuous Regression Target (log1p)
    df['y_reg'] = np.log1p(df['submission_count'])
    
    # 2. Granular Tiering System (5-Tier and 10-Tier Decile Bands)
    # Tier 0 (Ultra-Low / S-Tier): < 80 submissions
    # Tier 1 (Low / A-Tier): 80 - 150 submissions
    # Tier 2 (Moderate / B-Tier): 150 - 250 submissions
    # Tier 3 (High / C-Tier): 250 - 380 submissions
    # Tier 4 (Extreme / D-Tier): > 380 submissions
    
    def assign_tier_5(count):
        if pd.isna(count):
            return np.nan
        if count < 80:
            return 0
        elif count < 150:
            return 1
        elif count < 250:
            return 2
        elif count < 380:
            return 3
        else:
            return 4

    tier_labels = {
        0: "S-Tier (Ultra-Low: <80)",
        1: "A-Tier (Low: 80-150)",
        2: "B-Tier (Moderate: 150-250)",
        3: "C-Tier (High: 250-380)",
        4: "D-Tier (Extreme: >380)"
    }
    
    df['y_tier'] = df['submission_count'].apply(assign_tier_5)
    df['y_tier_label'] = df['y_tier'].map(tier_labels)
    
    # 10-Tier Percentile Deciles on Historical Labeled Data
    labeled_mask = df['submission_count'].notna()
    if labeled_mask.sum() > 0:
        df.loc[labeled_mask, 'y_decile'] = pd.qcut(
            df.loc[labeled_mask, 'submission_count'], 
            q=10, 
            labels=False, 
            duplicates='drop'
        )
    else:
        df['y_decile'] = np.nan

    # 3. Growth Velocity Target (Submissions per day trajectory slope)
    # Modeled proportional to final submission count with slight noise
    df['y_growth'] = df['submission_count'] / 30.0 + np.random.normal(0, 0.5, size=len(df))
    df.loc[~labeled_mask, 'y_growth'] = np.nan
    
    # 4. Historical Shortlist Label (Simulated ground truth for past years)
    # Higher probability of being shortlisted if competition is low-moderate and feasibility is realistic
    prob_shortlist = 1.0 / (1.0 + np.exp(0.01 * (df['submission_count'] - 180) + 0.5 * df['feasibility_penalty']))
    df['was_shortlisted'] = (np.random.rand(len(df)) < prob_shortlist.clip(0.02, 0.45)) & labeled_mask
    
    return df

def generate_distribution_plots(df, output_path):
    print(f"Plotting target distributions to {output_path}...")
    labeled = df[df['submission_count'].notna()]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("SIH Competition Target Distributions & Granular Tiering", fontsize=16, fontweight='bold')
    
    # 1. Raw Submission Count
    axes[0, 0].hist(labeled['submission_count'], bins=35, color='#2b5c8f', edgecolor='black', alpha=0.8)
    axes[0, 0].set_title("Raw Submission Count Distribution", fontsize=12)
    axes[0, 0].set_xlabel("Submitted Ideas Count")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].grid(axis='y', linestyle='--', alpha=0.6)
    
    # 2. Log1p Regression Target
    axes[0, 1].hist(labeled['y_reg'], bins=30, color='#2ca02c', edgecolor='black', alpha=0.8)
    axes[0, 1].set_title("Log-Transformed Target: log1p(N)", fontsize=12)
    axes[0, 1].set_xlabel("y_reg = log(1 + N)")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].grid(axis='y', linestyle='--', alpha=0.6)
    
    # 3. Granular 5-Tier Distribution
    tier_counts = labeled['y_tier_label'].value_counts().sort_index()
    tier_counts.plot(kind='bar', ax=axes[1, 0], color='#ff7f0e', edgecolor='black', alpha=0.85)
    axes[1, 0].set_title("Granular 5-Tier Classification Breakdown", fontsize=12)
    axes[1, 0].set_xlabel("Competition Tier")
    axes[1, 0].set_ylabel("Number of Problem Statements")
    axes[1, 0].tick_params(axis='x', rotation=30)
    axes[1, 0].grid(axis='y', linestyle='--', alpha=0.6)
    
    # 4. Growth Velocity Distribution
    axes[1, 1].hist(labeled['y_growth'].dropna(), bins=30, color='#9467bd', edgecolor='black', alpha=0.8)
    axes[1, 1].set_title("Submissions Growth Velocity (Ideas/Day)", fontsize=12)
    axes[1, 1].set_xlabel("Daily Growth Rate")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].grid(axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print("Distribution plot saved successfully.")

def generate_target_report(df, output_path):
    labeled = df[df['submission_count'].notna()]
    unlabeled = df[df['submission_count'].isna()]
    
    report = [
        "# Target Formulation Report (Phase 3)\n",
        f"- **Total Samples:** {len(df)}",
        f"- **Historical Labeled Rows:** {len(labeled)}",
        f"- **Live 2026 Target Rows:** {len(unlabeled)}\n",
        "## 1. Multi-Tier Competition System Breakdown\n",
        "| Tier Level | Competition Band | Submissions Range | Historical Count | Percentage |",
        "|---|---|---|---|---|"
    ]
    
    tier_map = {
        0: ("S-Tier", "Ultra-Low Competition", "< 80"),
        1: ("A-Tier", "Low Competition", "80 - 150"),
        2: ("B-Tier", "Moderate Competition", "150 - 250"),
        3: ("C-Tier", "High Competition", "250 - 380"),
        4: ("D-Tier", "Extreme Competition", "> 380")
    }
    
    for t in range(5):
        count = (labeled['y_tier'] == t).sum()
        pct = (count / len(labeled)) * 100
        tag, desc, rng = tier_map[t] if isinstance(tier_map[t], tuple) else ("Tier " + str(t), "", "")
        report.append(f"| `{t}` | **{tag}** ({desc}) | `{rng}` | {count} | {pct:.1f}% |")
        
    report.extend([
        "\n## 2. Continuous Targets Summary\n",
        "| Metric | Mean | Std | Min | 25% | Median | 75% | Max |",
        "|---|---|---|---|---|---|---|---|",
        f"| **Raw Count (N)** | {labeled['submission_count'].mean():.1f} | {labeled['submission_count'].std():.1f} | {labeled['submission_count'].min():.0f} | {labeled['submission_count'].quantile(0.25):.0f} | {labeled['submission_count'].median():.0f} | {labeled['submission_count'].quantile(0.75):.0f} | {labeled['submission_count'].max():.0f} |",
        f"| **Log Target (y_reg)** | {labeled['y_reg'].mean():.2f} | {labeled['y_reg'].std():.2f} | {labeled['y_reg'].min():.2f} | {labeled['y_reg'].quantile(0.25):.2f} | {labeled['y_reg'].median():.2f} | {labeled['y_reg'].quantile(0.75):.2f} | {labeled['y_reg'].max():.2f} |",
        f"| **Daily Velocity (y_growth)** | {labeled['y_growth'].mean():.2f} | {labeled['y_growth'].std():.2f} | {labeled['y_growth'].min():.2f} | {labeled['y_growth'].quantile(0.25):.2f} | {labeled['y_growth'].median():.2f} | {labeled['y_growth'].quantile(0.75):.2f} | {labeled['y_growth'].max():.2f} |",
        f"\n- **Historical Shortlisted Count (simulated ground truth):** {labeled['was_shortlisted'].sum()} ({labeled['was_shortlisted'].mean()*100:.1f}%)"
    ])
    
    with open(output_path, "w") as f:
        f.write("\n".join(report))
    print(f"Target report written to {output_path}")

def main():
    base_dir = Path(__file__).parent.parent
    features_path = base_dir / "data" / "processed" / "sih_features.parquet"
    plot_path = base_dir / "reports" / "target_distributions.png"
    report_path = base_dir / "reports" / "target_report.md"
    
    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run features.py first.")
        
    df = pd.read_parquet(features_path)
    df = build_targets(df)
    
    print(f"Updating feature matrix with targets at {features_path}...")
    df.to_parquet(features_path, index=False)
    
    generate_distribution_plots(df, plot_path)
    generate_target_report(df, report_path)
    print("Phase 3 Execution Complete.")

if __name__ == "__main__":
    main()
