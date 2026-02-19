import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import logomaker

class MotifExplainer:
    """
    Provides explainability for the discovered motifs:
    1. Sequence Logos (Visualizing the PWM).
    2. Feature Importance (Information Content per position).
    3. Occurrences Map (Where the motif appears in sequences).
    """

    def plot_sequence_logo(self, pwm, title="Motif Logo"):
        """
        Plots the Sequence Logo using logomaker.
        pwm: List of dicts [{'A': 0.1, ...}, ...]
        """
        # Convert list of dicts to DataFrame for logomaker
        df = pd.DataFrame(pwm)
        
        # Logomaker expects 'A', 'C', 'G', 'T' columns
        # Calculate Information Content matrix for height
        n_df = logomaker.transform_matrix(df, from_type='probability', to_type='information')
        
        fig, ax = plt.subplots(figsize=(10, 3))
        logo = logomaker.Logo(n_df, ax=ax)
        
        ax.set_title(title)
        ax.set_ylabel("Information (bits)")
        ax.set_xlabel("Position")
        
        return fig

    def plot_feature_importance(self, pwm):
        """
        Plots the Importance Score (Information Content) for each position.
        """
        importance = []
        for pos in pwm:
            ic = 0
            for base, prob in pos.items():
                if prob > 0:
                    ic += prob * np.log2(prob / 0.25)
            importance.append(ic)
            
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(range(len(importance)), importance, color='teal')
        ax.set_title("Motif Importance Score per Position")
        ax.set_xlabel("Position")
        ax.set_ylabel("Importance (Bits)")
        
        return fig

    def scan_occurrences(self, sequences, pwm, threshold=0.8):
        """
        Scans sequences and returns positions where motif match > threshold.
        """
        # Placeholder for actual scanning logic
        # In a real scenario, this would return a list of (seq_idx, start_pos, score)
        pass 
