import os
import yaml
import re
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
import textstat
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import umap.umap_ as umap

# Helper to load config
def load_config(config_path="config.yaml"):
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Warning: {config_path} not found. Using defaults.")
        return {}

def build_positional_features(df, config):
    """
    Phase 2A: Positional / serial-order features
    """
    print("Building Positional Features (Phase 2A)...")
    df = df.copy()
    
    # Ensure necessary columns exist. If not, mock them for independent running.
    if 'global_index' not in df.columns:
        df['global_index'] = np.arange(len(df))
    if 'total_ps_count' not in df.columns:
        # Group by year and track if available, else use total length
        df['total_ps_count'] = len(df)
    if 'is_position_inferred' not in df.columns:
        df['is_position_inferred'] = True
    if 'ps_number' not in df.columns:
        df['ps_number'] = [f"PS{1000+i}" for i in range(len(df))]
        
    df['normalized_position'] = df['global_index'] / (df['total_ps_count'] - 1).clip(lower=1)
    
    page_size_candidates = config.get("page_size_candidates", [10, 20, 25])
    
    for k in page_size_candidates:
        df[f'page_number_{k}'] = (df['global_index'] // k) + 1
        df[f'position_in_page_{k}'] = df['global_index'] % k
        # Edge cases: first 2 or last 2 items on a page
        df[f'is_page_edge_{k}'] = (df[f'position_in_page_{k}'] <= 1) | (df[f'position_in_page_{k}'] >= k - 2)
        
    # Global serial-position buckets
    df['is_start'] = df['normalized_position'] <= 0.05
    df['is_early'] = (df['normalized_position'] > 0.05) & (df['normalized_position'] <= 0.25)
    df['is_middle'] = (df['normalized_position'] > 0.25) & (df['normalized_position'] <= 0.75)
    df['is_late'] = (df['normalized_position'] > 0.75) & (df['normalized_position'] <= 0.95)
    df['is_end'] = df['normalized_position'] > 0.95
    
    middle_idx = df['total_ps_count'] // 2
    df['is_exact_middle'] = (df['global_index'] >= middle_idx - 1) & (df['global_index'] <= middle_idx + 1)
    
    df['distance_from_start'] = df['global_index']
    df['distance_from_end'] = df['total_ps_count'] - 1 - df['global_index']
    df['distance_from_middle_raw'] = (df['global_index'] - middle_idx).abs()
    df['distance_from_middle_norm'] = df['distance_from_middle_raw'] / (df['total_ps_count'] / 2).clip(lower=1)
    
    # Check if ps_number ends in round numbers
    df['has_round_id'] = df['ps_number'].astype(str).str.contains(r'(00|50|0)$', regex=True)
    
    return df

def build_lexical_features(df, config):
    """
    Phase 2B: Lexical / NLP intimidation features
    """
    print("Building Lexical/NLP Features (Phase 2B)...")
    df = df.copy()
    
    if 'title' not in df.columns:
        df['title'] = "Mock Title"
    if 'description' not in df.columns:
        df['description'] = "This is a mock description about a smart portal chatbot for students."
        
    df['full_text'] = (df['title'].astype(str) + " " + df['description'].astype(str)).str.lower()
    
    # Default seeds if not in config (they should be expanded data-drivenly later)
    buzzwords = config.get("buzzword_list", ["smart", "portal", "chatbot", "attendance", "tourism", "farmer", "student", "complaint", "grievance", "mobile app"])
    barrier_words = config.get("barrier_keyword_list", ["fpga", "ros", "lidar", "sar", "bathymetry", "shapefile", "gis", "dicom", "webrtc", "wasm", "can bus", "firmware", "satellite"])
    
    buzz_pattern = re.compile(r'\b(' + '|'.join(map(re.escape, buzzwords)) + r')\b')
    barrier_pattern = re.compile(r'\b(' + '|'.join(map(re.escape, barrier_words)) + r')\b')
    
    df['buzzword_count'] = df['full_text'].apply(lambda x: len(buzz_pattern.findall(x)))
    df['barrier_keyword_count'] = df['full_text'].apply(lambda x: len(barrier_pattern.findall(x)))
    
    # Readability and counts
    def safe_flesch(text):
        try:
            return textstat.flesch_kincaid_grade(text)
        except:
            return 0.0

    df['readability_score'] = df['full_text'].apply(safe_flesch)
    df['word_count'] = df['full_text'].str.split().str.len().fillna(0)
    df['char_count'] = df['full_text'].str.len().fillna(0)
    
    df['has_public_dataset'] = df['full_text'].str.contains(r'\b(available|open|public dataset)\b', regex=True)
    df['has_reference_links'] = df['full_text'].str.contains(r'http[s]?://', regex=True)
    df['attachment_count'] = df['full_text'].apply(lambda x: len(re.findall(r'\b(attachment|appendix)\b', x)))
    
    df = df.drop(columns=['full_text'])
    return df

def build_org_features(df):
    """
    Phase 2C: Organization & domain hierarchy
    """
    print("Building Organization Features (Phase 2C)...")
    df = df.copy()
    
    if 'organization' not in df.columns:
        df['organization'] = "Ministry of Mock Data"
    if 'category' not in df.columns:
        df['category'] = "Software"
        
    df['organization_norm'] = df['organization'].astype(str).str.lower()
    
    # Tiering
    tier1 = ['isro', 'drdo', 'mod', 'ntro', 'navy', 'iaf', 'army']
    tier2 = ['mohfw', 'coal', 'steel', 'railways', 'agriculture', 'power', 'finance']
    
    def get_tier(org):
        if any(t in org for t in tier1): return 1
        if any(t in org for t in tier2): return 2
        return 3
        
    df['org_tier_hand'] = df['organization_norm'].apply(get_tier)
    
    # Mock clustering if submission_count is missing (requires historical data)
    if 'submission_count' in df.columns and not df['submission_count'].isnull().all():
        org_stats = df.groupby('organization_norm')['submission_count'].agg(['mean', 'median']).fillna(0)
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        org_stats['org_cluster_data'] = kmeans.fit_predict(org_stats)
        df = df.merge(org_stats[['org_cluster_data']], left_on='organization_norm', right_index=True, how='left')
    else:
        # Dummy cluster
        df['org_cluster_data'] = 0
        
    df['is_hardware'] = df['category'].astype(str).str.lower() == 'hardware'
    
    df = df.drop(columns=['organization_norm'])
    return df

def build_embeddings(df, config):
    """
    Phase 2D: Semantic embeddings
    """
    print("Building Semantic Embeddings (Phase 2D)...")
    df = df.copy()
    
    model_name = config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    pca_dims = config.get("embedding_pca_dims", 16)
    umap_dims = config.get("embedding_umap_dims", 16)
    
    full_texts = (df['title'].astype(str) + " " + df['description'].astype(str)).tolist()
    
    # Fast transformer model
    model = SentenceTransformer(model_name)
    print("  Computing embeddings...")
    embeddings = model.encode(full_texts, show_progress_bar=True)
    
    print("  Reducing dimensions (PCA & UMAP)...")
    n_samples = embeddings.shape[0]
    
    # Adjust dims if there are fewer samples than requested dims
    effective_pca_dims = min(pca_dims, n_samples)
    effective_umap_dims = min(umap_dims, n_samples - 2) if n_samples > 2 else 1 # UMAP needs n_neighbors > n_components typically
    
    if n_samples > 1:
        pca = PCA(n_components=effective_pca_dims)
        pca_emb = pca.fit_transform(embeddings)
        for i in range(effective_pca_dims):
            df[f'emb_pca_{i}'] = pca_emb[:, i]
            
    if n_samples > 2:
        # Disable UMAP parallelization to avoid issues in some envs
        reducer = umap.UMAP(n_components=effective_umap_dims, n_neighbors=min(15, n_samples-1), random_state=42)
        umap_emb = reducer.fit_transform(embeddings)
        for i in range(effective_umap_dims):
            df[f'emb_umap_{i}'] = umap_emb[:, i]
            
    return df

def build_feasibility_features(df, config):
    """
    Phase 2E: Build-feasibility features
    """
    print("Building Feasibility Features (Phase 2E)...")
    df = df.copy()
    
    full_text = (df['title'].astype(str) + " " + df['description'].astype(str)).str.lower()
    
    df['math_symbol_count'] = full_text.apply(lambda x: len(re.findall(r'[\+\-\*\/\=\<\>\Σ\∫\π\θ]', x)))
    df['proof_language_count'] = full_text.apply(lambda x: len(re.findall(r'\b(prove|formal verification|theorem|convergence)\b', x)))
    df['specialized_hw_count'] = full_text.apply(lambda x: len(re.findall(r'\b(embedded|real-time|fpga|asic|custom hardware|rtos)\b', x)))
    
    df['is_isro_drdo_flag'] = df.get('org_tier_hand', pd.Series(0, index=df.index)) == 1
    
    # Feasibility Penalty
    fw = config.get("feasibility_weights", {"math": 0.25, "proof": 0.25, "hardware": 0.25, "isro_drdo": 0.25})
    
    raw_penalty = (
        fw["math"] * df['math_symbol_count'] +
        fw["proof"] * df['proof_language_count'] +
        fw["hardware"] * df['specialized_hw_count'] +
        fw["isro_drdo"] * df['is_isro_drdo_flag'].astype(int)
    )
    
    # Z-score (handle zero variance)
    if raw_penalty.std() > 0:
        df['feasibility_penalty'] = (raw_penalty - raw_penalty.mean()) / raw_penalty.std()
    else:
        df['feasibility_penalty'] = 0.0
        
    return df

def generate_feature_dictionary(df, output_path):
    print(f"Generating feature dictionary at {output_path}...")
    lines = ["# Feature Dictionary\n", "| Feature | Type | Null Count | Variance (if numeric) |", "|---|---|---|---|"]
    for col in df.columns:
        dtype = str(df[col].dtype)
        nulls = df[col].isnull().sum()
        var = ""
        if pd.api.types.is_numeric_dtype(df[col]):
            try:
                var = f"{df[col].var():.4f}"
            except:
                pass
        lines.append(f"| `{col}` | {dtype} | {nulls} | {var} |")
        
    with open(output_path, "w") as f:
        f.write("\n".join(lines))

def main():
    base_dir = Path(__file__).parent.parent
    config_path = base_dir / "config.yaml"
    config = load_config(config_path)
    
    input_path = base_dir / "data" / "processed" / "sih_master.parquet"
    output_path = base_dir / "data" / "processed" / "sih_features.parquet"
    dict_path = base_dir / "reports" / "feature_dictionary.md"
    
    # If Phase 1 hasn't run, create dummy data for testing Phase 2 independently
    if not input_path.exists():
        print(f"Input data not found at {input_path}. Generating dummy data for Phase 2 validation.")
        df = pd.DataFrame({
            "ps_number": ["PS1001", "PS1002", "PS1003", "PS1050", "PS1055"],
            "title": ["Smart Portal", "FPGA ROS Integration", "Student Attendance", "Advanced Mathematics Verification", "Simple App"],
            "description": [
                "A smart portal for student attendance and complaints with a chatbot.",
                "Real-time processing using FPGA, ROS, and LiDAR for drone applications.",
                "Basic mobile app for taking student attendance securely.",
                "Formal verification and proof of convergence for deep learning theorems. Σ = mc^2.",
                "A simple mobile app for students with no complex hardware."
            ],
            "organization": ["Ministry of Education", "DRDO", "AICTE", "ISRO", "State Board"],
            "category": ["Software", "Hardware", "Software", "Software", "Software"],
            "submission_count": [500, 15, 300, 20, 400],
            "global_index": [0, 1, 2, 3, 4],
            "total_ps_count": [5, 5, 5, 5, 5],
            "is_position_inferred": [False]*5
        })
    else:
        df = pd.read_parquet(input_path)
        
    df = build_positional_features(df, config)
    df = build_lexical_features(df, config)
    df = build_org_features(df)
    df = build_embeddings(df, config)
    df = build_feasibility_features(df, config)
    
    print(f"Writing features to {output_path}...")
    df.to_parquet(output_path, index=False)
    
    generate_feature_dictionary(df, dict_path)
    print("Phase 2 Execution Complete.")

if __name__ == "__main__":
    main()
