
import os
import numpy as np
import matplotlib.pyplot as plt
plt.switch_backend('Agg')
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def load_data_simple(healthy_file, unhealthy_file, max_len=1000):
    """
    Loads sequences for classical ML.
    """
    def parse_fasta(params):
        seqs = []
        try:
            with open(params) as f:
                lines = f.readlines()
                for i in range(1, len(lines), 2): # Simple parser for single-line fasta
                    s = lines[i].strip().upper()
                    if len(s) > max_len: s = s[:max_len]
                    seqs.append(s)
        except Exception as e:
            print(f"Error loading {params}: {e}")
        return seqs

    healthy = parse_fasta(healthy_file)
    unhealthy = parse_fasta(unhealthy_file)
    
    # Simple One-Hot Encoding flattened
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1], 'N': [0,0,0,0]}
    
    def encode(seq_list):
        encoded = []
        for seq in seq_list:
            mat = []
            for base in seq:
                mat.extend(mapping.get(base, [0,0,0,0]))
            # Pad if needed (flattened)
            while len(mat) < max_len * 4:
                mat.extend([0,0,0,0])
            encoded.append(mat)
        return np.array(encoded)

    X_h = encode(healthy)
    X_u = encode(unhealthy)
    
    if len(X_h) == 0 or len(X_u) == 0:
        return None, None

    X = np.concatenate([X_h, X_u])
    y = np.array([0]*len(healthy) + [1]*len(unhealthy))
    
    return X, y

def train_and_visualize_fallback(gene_name, healthy_path, unhealthy_path):
    print(f"--- Training RF Fallback Model for {gene_name} ---")
    
    # We use a shorter length for RF to be fast/interpretable
    max_len = 200 # Focus on the injection window
    X, y = load_data_simple(healthy_path, unhealthy_path, max_len=max_len)
    
    if X is None:
        print(f"Skipping {gene_name} (No Data)")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"RF Test Accuracy: {acc*100:.2f}%")
    
    # Explainability: Feature Importance
    importances = clf.feature_importances_
    # Reshape back to (L, 4) and sum to get importance per position
    reshaped_imp = importances.reshape(-1, 4)
    pos_importance = np.sum(reshaped_imp, axis=1)
    
    plt.figure(figsize=(10, 2))
    sns.heatmap([pos_importance], cmap='viridis', cbar=True)
    plt.title(f"{gene_name} Feature Importance (Motif Location)")
    plt.xlabel("Sequence Position")
    plt.yticks([])
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    # Save as the same name so App picks it up
    plt.savefig(f"results/{gene_name}_attention_heatmap.png")
    print(f"Saved fallback heatmap to results/{gene_name}_attention_heatmap.png")

if __name__ == "__main__":
    genes = [
        ("APP", "New Dataset/Augmented/app_unhealthy.fasta", "New Dataset/app_healthy.fasta"),
        ("PSEN1", "New Dataset/Augmented/psen1_unhealthy_combined.fasta", "New Dataset/psen1_healthy_combined.fasta"),
        ("PSEN2", "New Dataset/Augmented/psen2_unhealthy_combined.fasta", "New Dataset/psen2_healthy_combined.fasta")
    ]
    
    for gene, unh, hea in genes:
        train_and_visualize_fallback(gene, hea, unh)
