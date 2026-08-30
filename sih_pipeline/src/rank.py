import os
import pickle
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def prepare_inference_data(df, feature_cols):
    X = df[feature_cols].copy()
    for col in X.select_dtypes(include=['bool']).columns:
        X[col] = X[col].astype(int)
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = X[col].astype('category')
    return X

def compute_team_fit_scores(df, config):
    team_skills = config.get("team_skills", [])
    if not team_skills:
        print("No team skills provided in config.yaml. Setting Team-Fit scores to 0.0.")
        return np.zeros(len(df))
        
    model_name = config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"Embedding team skills using {model_name}...")
    st_model = SentenceTransformer(model_name)
    
    skill_embeddings = st_model.encode(team_skills)
    team_profile = np.mean(skill_embeddings, axis=0, keepdims=True)
    team_profile /= np.linalg.norm(team_profile)
    
    full_texts = (df['title'].astype(str) + " " + df['description'].astype(str)).tolist()
    ps_embeddings = st_model.encode(full_texts)
    ps_norms = np.linalg.norm(ps_embeddings, axis=1, keepdims=True)
    ps_norms[ps_norms == 0] = 1.0
    ps_embeddings /= ps_norms
    
    similarities = np.dot(ps_embeddings, team_profile.T).flatten()
    return similarities

def generate_disclosure_notes(row):
    org = str(row.get('organization', '')).upper()
    cat = str(row.get('category', '')).lower()
    title = str(row.get('title', '')).lower()
    
    notes = []
    if 'ISRO' in org or 'SPACE' in title:
        notes.append("Real-time high-resolution satellite feeds are restricted; openly state usage of historical open ISRO/Bhuvan or Sentinel/Copernicus public test data for prototype validation.")
    elif 'DRDO' in org or 'DEFENSE' in title:
        notes.append("Classified defense telemetry is not public; explicitly pitch algorithmic architecture tested on open-source synthetic sensor data.")
    elif 'health' in title or 'medical' in title:
        notes.append("Clinical patient data cannot be gathered in 36 hrs; openly present model evaluated on public MIMIC/Kaggle de-identified datasets.")
    elif cat == 'hardware':
        notes.append("Custom ASIC/embedded PCBs cannot be fully fabricated on-site; pitch with commercially available dev-boards (ESP32/Raspberry Pi) and interactive digital twin simulation.")
    else:
        notes.append("End-to-end full ministry database integration simulated via authenticated REST API mock endpoints with synthetic database seeds.")
        
    return " ".join(notes)

def generate_rationale(row):
    comp_band = "Ultra-Low" if row['predicted_n'] < 100 else ("Low" if row['predicted_n'] < 160 else "Moderate")
    fit_desc = "Strong alignment with team skill profile" if row['team_fit_score'] > 0.4 else "Solid general software engineering match"
    feas_desc = "Highly feasible for 36-hour hackathon MVP" if row['feasibility_score'] > 0 else "Moderate build complexity requiring disciplined scoping"
    return f"{comp_band} competition pressure (est. ~{int(row['predicted_n'])} submissions). {fit_desc}. {feas_desc}."

def main():
    base_dir = Path(__file__).parent.parent
    config_path = base_dir / "config.yaml"
    features_path = base_dir / "data" / "processed" / "sih_features.parquet"
    model_path = base_dir / "models" / "final_model.pkl"
    out_csv = base_dir / "reports" / "top_recommendations.csv"
    out_md = base_dir / "reports" / "top_recommendations.md"
    
    config = load_config(config_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}. Run train.py first.")
        
    with open(model_path, "rb") as f:
        artifacts = pickle.load(f)
        
    models = artifacts['models']
    feature_cols = artifacts['feature_cols']
    
    df_all = pd.read_parquet(features_path)
    df_2026 = df_all[df_all['year'] == 2026].copy()
    
    # Filter by track if specified
    track = config.get("track", "software").lower()
    if track == "software":
        df_2026 = df_2026[~df_2026['is_hardware']].copy()
    elif track == "hardware":
        df_2026 = df_2026[df_2026['is_hardware']].copy()
        
    print(f"Scoring {len(df_2026)} SIH 2026 problem statements (Track: {track})...")
    
    X_2026 = prepare_inference_data(df_2026, feature_cols)
    X_num = X_2026.select_dtypes(include=[np.number]).fillna(0)
    
    # Predictions
    pred_lgb = models['lgb'].predict(X_2026)
    pred_xgb = models['xgb'].predict(X_num)
    pred_cb = models['cb'].predict(X_num)
    
    pred_log = 0.45 * pred_lgb + 0.30 * pred_xgb + 0.25 * pred_cb
    df_2026['predicted_n'] = np.clip(np.expm1(pred_log), a_min=10, a_max=None)
    
    # Quantile intervals
    df_2026['pred_lo'] = np.clip(np.expm1(models['lgb_lo'].predict(X_2026)), a_min=5, a_max=None)
    df_2026['pred_hi'] = np.clip(np.expm1(models['lgb_hi'].predict(X_2026)), a_min=15, a_max=None)
    
    # SFI Components
    # 1. Competition Score = -log10(max(N_hat, 10))
    df_2026['competition_score'] = -np.log10(df_2026['predicted_n'].clip(lower=10))
    # Normalize to mean 0, std 1
    comp_std = df_2026['competition_score'].std()
    if comp_std > 0:
        df_2026['competition_score_z'] = (df_2026['competition_score'] - df_2026['competition_score'].mean()) / comp_std
    else:
        df_2026['competition_score_z'] = 0.0
        
    # 2. Feasibility Score = -feasibility_penalty (higher is easier)
    df_2026['feasibility_score'] = -df_2026['feasibility_penalty']
    
    # 3. Team-Fit Score
    df_2026['team_fit_score'] = compute_team_fit_scores(df_2026, config)
    tf_std = df_2026['team_fit_score'].std()
    if tf_std > 0:
        df_2026['team_fit_score_z'] = (df_2026['team_fit_score'] - df_2026['team_fit_score'].mean()) / tf_std
    else:
        df_2026['team_fit_score_z'] = 0.0
        
    # Composite Strategic Fit Index (SFI)
    weights = config.get("sfi_weights", {"competition": 0.5, "feasibility": 0.3, "team_fit": 0.2})
    w1, w2, w3 = weights["competition"], weights["feasibility"], weights["team_fit"]
    
    df_2026['strategic_fit_index'] = (
        w1 * df_2026['competition_score_z'] +
        w2 * df_2026['feasibility_score'] +
        w3 * df_2026['team_fit_score_z']
    )
    
    # Annotate rationales and disclosure notes
    df_2026['rationale'] = df_2026.apply(generate_rationale, axis=1)
    df_2026['disclosure_notes'] = df_2026.apply(generate_disclosure_notes, axis=1)
    
    # Sort by Strategic Fit Index
    ranked_df = df_2026.sort_values(by='strategic_fit_index', ascending=False).reset_index(drop=True)
    ranked_df['rank'] = ranked_df.index + 1
    
    cols_to_export = [
        'rank', 'ps_number', 'title', 'organization', 'theme', 'category',
        'predicted_n', 'pred_lo', 'pred_hi', 'competition_score', 'feasibility_score',
        'team_fit_score', 'strategic_fit_index', 'rationale', 'disclosure_notes'
    ]
    
    ranked_df[cols_to_export].to_csv(out_csv, index=False)
    print(f"Saved complete ranked predictions to {out_csv}")
    
    # Generate Top 20 Markdown Report
    top_20 = ranked_df.head(20)
    
    md_lines = [
        "# SIH 2026 Strategic Recommendations (Top 20 Problem Statements)\n",
        f"- **Configured Track Filter**: `{track.upper()}`",
        f"- **Weights**: Competition `{w1*100:.0f}%` | Feasibility `{w2*100:.0f}%` | Team Fit `{w3*100:.0f}%`\n",
        "| Rank | PS Number | Organization | Title | Pred N (90% CI) | SFI Score | Strategic Rationale |",
        "|---|---|---|---|---|---|---|"
    ]
    
    for _, row in top_20.iterrows():
        ci_str = f"**{int(row['predicted_n'])}** ({int(row['pred_lo'])}-{int(row['pred_hi'])})"
        md_lines.append(
            f"| `#{row['rank']}` | **`{row['ps_number']}`** | {row['organization']} | {row['title']} | {ci_str} | **`{row['strategic_fit_index']:.2f}`** | {row['rationale']} |"
        )
        
    md_lines.extend([
        "\n## Detailed Top 10 Breakdown & Disclosure Notes\n",
        "Every top pick carries full disclosure requirements for pitch transparency:\n"
    ])
    
    for _, row in top_20.head(10).iterrows():
        md_lines.extend([
            f"### #{row['rank']}. {row['ps_number']} — {row['title']}",
            f"- **Organization**: `{row['organization']}` | **Theme**: `{row['theme']}`",
            f"- **Predicted Submission Count**: `{int(row['predicted_n'])}` (Confidence Interval: `{int(row['pred_lo'])}` – `{int(row['pred_hi'])}`)",
            f"- **Strategic Fit Index**: `{row['strategic_fit_index']:.3f}` (Comp: `{row['competition_score_z']:.2f}`, Feas: `{row['feasibility_score']:.2f}`, Fit: `{row['team_fit_score_z']:.2f}`)",
            f"- **Strategic Rationale**: {row['rationale']}",
            f"- **Mandatory Pitch Disclosure Notes**: *{row['disclosure_notes']}*",
            ""
        ])
        
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
        
    print(f"Top 20 strategic report generated at {out_md}")
    print("Phase 5 Execution Complete.")

if __name__ == "__main__":
    main()
