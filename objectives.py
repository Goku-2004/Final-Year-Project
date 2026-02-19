import numpy as np
import math
from numpy.lib.stride_tricks import sliding_window_view

class MotifObjectives:
    """
    Defines the multi-objective fitness functions for Motif Discovery:
    1. Enrichment: Frequency in Foreground vs Background.
    2. Discriminability: Relative Entropy (KL-Divergence).
    3. Stability: Robustness to small variations.
    """

    def __init__(self, foreground_sequences, background_sequences, background_freq=None):
        self.bg_freq = background_freq if background_freq else {'A': 0.25, 'T': 0.25, 'C': 0.25, 'G': 0.25}
        
        # Precompute integer-encoded sequences for fast processing
        # Map: A->0, C->1, G->2, T->3. Others -> -1 (ignored)
        self.map_dict = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        
        self.fg_encoded = [self._encode_sequence(s) for s in foreground_sequences]
        self.bg_encoded = [self._encode_sequence(s) for s in background_sequences]

    def _encode_sequence(self, seq):
        # Convert string to numpy array of ints
        arr = np.array([self.map_dict.get(base, -1) for base in seq], dtype=np.int8)
        # Filter out invalid bases (optional, or handle in scoring)
        return arr

    def _calculate_max_score_vectorized(self, encoded_seq, pwm_matrix):
        """
        Scans a sequence (int array) with a PWM matrix (4 x MotifLen) and returns max score.
        pwm_matrix: shape (4, L). Row 0=A, 1=C, 2=G, 3=T.
        """
        # pwm_matrix is (4, L). 
        # encoded_seq is (N,) where values are 0..3.
        
        L = pwm_matrix.shape[1]
        N = len(encoded_seq)
        if N < L:
            return -float('inf')
        
        # 1. Map sequence to scores
        # We want an array of shape (N, L) where (i, j) is score of base at i+j
        # Actually easier: Map whole sequence to scores for each base type?
        # Better: Use sliding_window_view to get (N-L+1, L) array of indices
        
        try:
            windows = sliding_window_view(encoded_seq, window_shape=L)
            # windows shape: (N-L+1, L)
            
            # We need to look up scores. 
            # pwm_matrix has scores for (Base, Position).
            # We want specific scores for (windows[i, j], j).
            
            # Advanced indexing:
            # We want to select from pwm_matrix at column 0..L-1 match row windows[:, 0..L-1]
            # Construct indices
            row_indices = windows # (N-L+1, L) - these are the base indices 0..3
            col_indices = np.arange(L) # (L,) broadcast to (N-L+1, L)
            
            # Mask invalid bases (-1)
            valid_mask = (row_indices >= 0)
            
            # Safe indexing (clip -1 to 0 temporarily, result will be masked)
            safe_rows = np.maximum(row_indices, 0)
            
            scores = pwm_matrix[safe_rows, col_indices] # Shape (N-L+1, L)
            
            # Zero out scores for invalid bases
            scores = np.where(valid_mask, scores, -float('inf'))
            
            # Sum scores across window (axis 1)
            window_scores = np.sum(scores, axis=1)
            
            return np.max(window_scores)
            
        except Exception as e:
            # Fallback for very short seqs or errors
            return -float('inf')

    def calculate_enrichment(self, pwm):
        """
        Objective 1: Enrichment
        """
        # Convert PWM list of dicts to 4xL matrix
        # Rows: A, C, G, T
        cols = ['A', 'C', 'G', 'T']
        L = len(pwm)
        matrix = np.zeros((4, L))
        
        for j, pos_dict in enumerate(pwm):
            for i, base in enumerate(cols):
                bg = self.bg_freq.get(base, 0.25)
                val = pos_dict.get(base, 0.0)
                # Log-odds score
                matrix[i, j] = math.log2(max(val, 1e-9)/bg + 1e-9)
        
        fg_scores = [self._calculate_max_score_vectorized(seq, matrix) for seq in self.fg_encoded]
        bg_scores = [self._calculate_max_score_vectorized(seq, matrix) for seq in self.bg_encoded]
        
        avg_fg = np.mean(fg_scores)
        avg_bg = np.mean(bg_scores)
        
        return avg_fg - avg_bg

    def calculate_discriminability(self, pwm):
        """
        Objective 2: Discriminability (Information Content / Relative Entropy)
        """
        ic_score = 0
        for pos_dist in pwm:
            for base, prob in pos_dist.items():
                if prob > 0:
                    bg_prob = self.bg_freq.get(base, 0.25)
                    ic_score += prob * math.log2(prob / bg_prob + 1e-6)
        return ic_score

    def calculate_stability(self, pwm):
        """
        Objective 3: Stability
        """
        stability_score = 0
        for pos_dist in pwm:
            max_p = max(pos_dist.values())
            stability_score += max_p
        
        return stability_score / len(pwm)

    def evaluate(self, individual):
        """
        Evaluates an individual (PWM or Consensus String) on all 3 objectives.
        """
        if isinstance(individual, str):
            individual = self._string_to_pwm(individual)
            
        enrichment = self.calculate_enrichment(individual)
        discriminability = self.calculate_discriminability(individual)
        stability = self.calculate_stability(individual)
        
        return (enrichment, discriminability, stability)

    def get_motif_scores(self, pwm):
        """
        Returns the raw max scores for Foreground and Background sequences.
        Used for calculating classification accuracy.
        """
        # Convert PWM list of dicts to 4xL matrix if needed, or assume it's passed as list of dicts
        if isinstance(pwm, list) and isinstance(pwm[0], dict):
             # Convert to matrix
            cols = ['A', 'C', 'G', 'T']
            L = len(pwm)
            matrix = np.zeros((4, L))
            for j, pos_dict in enumerate(pwm):
                for i, base in enumerate(cols):
                    bg = self.bg_freq.get(base, 0.25)
                    val = pos_dict.get(base, 0.0)
                    matrix[i, j] = math.log2(max(val, 1e-9)/bg + 1e-9)
        else:
             # Assume it's already a matrix or handle error
             return [], []

        fg_scores = [self._calculate_max_score_vectorized(seq, matrix) for seq in self.fg_encoded]
        bg_scores = [self._calculate_max_score_vectorized(seq, matrix) for seq in self.bg_encoded]
        
        return fg_scores, bg_scores
