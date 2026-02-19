
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from dl_models import build_cnn_attention_model

def load_data_for_dl(healthy_file, unhealthy_file, max_len=1000):
    """
    Loads and one-hot encodes sequences for DL.
    """
    from objectives import MotifObjectives # Reuse existing encoding logic if possible
    
    # Quick custom loader to ensure 1-hot encoding
    def parse_fasta(params):
        seqs = []
        with open(params) as f:
            lines = f.readlines()
            for i in range(1, len(lines), 2): # Simple parser for single-line fasta
                s = lines[i].strip().upper()
                if len(s) > max_len: s = s[:max_len]
                seqs.append(s)
        return seqs

    healthy = parse_fasta(healthy_file)
    unhealthy = parse_fasta(unhealthy_file)
    
    # One-hot encoding map
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1], 'N': [0,0,0,0]}
    
    def encode(seq_list):
        encoded = []
        for seq in seq_list:
            mat = []
            for base in seq:
                mat.append(mapping.get(base, [0,0,0,0]))
            # Pad if needed
            while len(mat) < max_len:
                mat.append([0,0,0,0])
            encoded.append(mat)
        return np.array(encoded)

    X_h = encode(healthy)
    X_u = encode(unhealthy)
    
    X = np.concatenate([X_h, X_u])
    # Labels: 0 for healthy, 1 for unhealthy (Alzheimer's)
    y = np.array([0]*len(healthy) + [1]*len(unhealthy))
    
    return X, y

def train_and_visualize(gene_name, healthy_path, unhealthy_path):
    print(f"--- Training DL Model for {gene_name} ---")
    
    max_len = 1000
    X, y = load_data_for_dl(healthy_path, unhealthy_path, max_len=max_len)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = build_cnn_attention_model(max_len, 4)
    model.fit(X_train, y_train, epochs=10, batch_size=8, verbose=1, validation_data=(X_test, y_test))
    
    # Evaluate
    preds, _ = model.predict(X_test)
    preds = (preds > 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    print(f"Test Accuracy: {acc*100:.2f}%")
    
    # Explainability: Extract Attention Weights from a Test Positive Sample
    positives = np.where(y_test == 1)[0]
    if len(positives) > 0:
        sample_idx = positives[0]
        sample_seq = X_test[sample_idx:sample_idx+1]
        
        _, att_weights = model.predict(sample_seq)
        
        # Reshape attention to match pooled size
        att_weights = att_weights.flatten()
        
        plt.figure(figsize=(10, 2))
        sns.heatmap([att_weights], cmap='viridis', cbar=True)
        plt.title(f"{gene_name} Attention Map (Motif Location)")
        plt.xlabel("Pooled Sequence Position")
        plt.yticks([])
        plt.tight_layout()
        os.makedirs("results", exist_ok=True)
        plt.savefig(f"results/{gene_name}_attention_heatmap.png")
        print(f"Saved attention heatmap to results/{gene_name}_attention_heatmap.png")

if __name__ == "__main__":
    genes = [
        ("APP", "New Dataset/Augmented/app_unhealthy.fasta", "New Dataset/app_healthy.fasta"),
        ("PSEN1", "New Dataset/Augmented/psen1_unhealthy_combined.fasta", "New Dataset/psen1_healthy_combined.fasta"),
        ("PSEN2", "New Dataset/Augmented/psen2_unhealthy_combined.fasta", "New Dataset/psen2_healthy_combined.fasta")
    ]
    
    for gene, unh, hea in genes:
        if os.path.exists(unh):
            train_and_visualize(gene, hea, unh)
