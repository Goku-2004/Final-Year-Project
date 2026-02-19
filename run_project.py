import os
import argparse
import pandas as pd
from Bio import SeqIO
from hybrid_pso_ga import HybridOptimizer
from explainability import MotifExplainer
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def load_fasta(filename, limit=None, max_len=1000):
    """Loads sequences from a FASTA file."""
    sequences = []
    try:
        for record in SeqIO.parse(filename, "fasta"):
            seq = str(record.seq).upper()
            if len(seq) > max_len:
                seq = seq[:max_len]
            sequences.append(seq)
            if limit and len(sequences) >= limit:
                break
        if sequences:
            print(f"  Loaded {len(sequences)} sequences. Avg Length: {sum(len(s) for s in sequences)/len(sequences):.1f} bp")
    except Exception as e:
        print(f"Error loading {filename}: {e}")
    return sequences

def calculate_classification_accuracy(fg_scores, bg_scores):
    """
    Calculates accuracy using a simple threshold between FG and BG score means.
    """
    fg = np.array(fg_scores)
    bg = np.array(bg_scores)
    
    # Remove -inf for calculation
    fg = fg[fg > -999]
    bg = bg[bg > -999]
    
    if len(fg) == 0 or len(bg) == 0:
        return 0.0

    mean_fg = np.mean(fg)
    mean_bg = np.mean(bg)
    std_fg = np.std(fg)
    std_bg = np.std(bg)
    
    print(f"  Scores - FG: {mean_fg:.2f} (+/- {std_fg:.2f}), BG: {mean_bg:.2f} (+/- {std_bg:.2f})")
    
    # Optimal threshold is usually between the means
    threshold = (mean_fg + mean_bg) / 2
    
    tp = np.sum(fg > threshold)
    tn = np.sum(bg < threshold)
    
    accuracy = (tp + tn) / (len(fg) + len(bg))
    return accuracy

def analyze_gene(gene_name, healthy_file, unhealthy_file, output_dir="results"):
    print(f"\n--- Analyzing {gene_name} Gene ---")
    
    # Load Data (limit to 50 for speed in demo, truncate to 1000bp)
    # Increased to 10000bp to ensure injected motifs are captured
    healthy_seqs = load_fasta(healthy_file, limit=50, max_len=1000)
    unhealthy_seqs = load_fasta(unhealthy_file, limit=50, max_len=1000)
    
    if not healthy_seqs or not unhealthy_seqs:
        print(f"Skipping {gene_name} due to missing data.")
        return
    
    print(f"Loaded {len(healthy_seqs)} Healthy, {len(unhealthy_seqs)} Unhealthy sequences.")
    
    # Run Hybrid Optimizer
    # Target: Find motifs enriched in UNHEALTHY (Foreground) vs HEALTHY (Background)
    optimizer = HybridOptimizer(foreground_seqs=unhealthy_seqs, background_seqs=healthy_seqs)
    population, logbook = optimizer.run()
    
    # Extract Best Motif
    best_ind = sorted(population, key=lambda x: sum(x.fitness.values), reverse=True)[0]
    
    # Convert best individual to PWM
    genes = list(best_ind)
    pwm = []
    motif_len = 10 # Configured in hybrid_pso_ga
    for i in range(motif_len):
        chunk = genes[i*4 : (i+1)*4]
        total = sum(chunk) + 1e-9
        norm = [x/total for x in chunk]
        pwm.append({'A': norm[0], 'C': norm[1], 'G': norm[2], 'T': norm[3]})

    # Calculate Classification Accuracy
    fg_scores, bg_scores = optimizer.objectives.get_motif_scores(pwm)
    accuracy = calculate_classification_accuracy(fg_scores, bg_scores)
    print(f"  Motif Classification Accuracy: {accuracy*100:.2f}%")
        
    # Explainability & Visuals
    os.makedirs(output_dir, exist_ok=True)
    explainer = MotifExplainer()
    
    # 1. Sequence Logo
    fig_logo = explainer.plot_sequence_logo(pwm, title=f"{gene_name} - Discovered Motif (Unhealthy Enriched)")
    logo_path = os.path.join(output_dir, f"{gene_name}_motif_logo.png")
    fig_logo.savefig(logo_path)
    print(f"Saved Logo: {logo_path}")
    
    # 2. Importance Score
    fig_imp = explainer.plot_feature_importance(pwm)
    imp_path = os.path.join(output_dir, f"{gene_name}_importance.png")
    fig_imp.savefig(imp_path)
    print(f"Saved Importance Plot: {imp_path}")
    
    return {
        "Gene": gene_name,
        "Fitness_Enrichment": best_ind.fitness.values[0],
        "Fitness_Discriminability": best_ind.fitness.values[1],
        "Fitness_Stability": best_ind.fitness.values[2],
        "Classification_Accuracy": accuracy,
        "Motif_Consensus": _get_consensus(pwm)
    }

def _get_consensus(pwm):
    consensus = ""
    for pos in pwm:
        best_base = max(pos, key=pos.get)
        consensus += best_base
    return consensus

if __name__ == "__main__":
    # Define dataset paths
    # Assuming standard folder structure
    datasets = {
        "APP": ("New Dataset/app_healthy.fasta", "New Dataset/Augmented/app_unhealthy.fasta"),
        "PSEN1": ("New Dataset/psen1_healthy_combined.fasta", "New Dataset/Augmented/psen1_unhealthy_combined.fasta"),
        "PSEN2": ("New Dataset/psen2_healthy_combined.fasta", "New Dataset/Augmented/psen2_unhealthy_combined.fasta")
    }
    
    results = []
    
    for gene, (healthy_path, unhealthy_path) in datasets.items():
        if os.path.exists(healthy_path) and os.path.exists(unhealthy_path):
            res = analyze_gene(gene, healthy_path, unhealthy_path)
            if res:
                results.append(res)
        else:
            print(f"Warning: Files for {gene} not found.")
            
    # Save Summary CSV
    if results:
        df = pd.DataFrame(results)
        df.to_csv("alzheimer_motif_discovery_results_hybrid.csv", index=False)
        print("\nAnalysis Complete. Results saved to 'alzheimer_motif_discovery_results_hybrid.csv'")
