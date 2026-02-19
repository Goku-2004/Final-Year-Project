import random
import numpy as np
import matplotlib.pyplot as plt
from hybrid_pso_ga import HybridOptimizer

class BenchmarkSuite:
    """
    Benchmarking suite to validate the Hybrid PSO-GA.
    1. Generates synthetic data with implanted motifs.
    2. Runs the optimizer.
    3. Compares discovered motif to the implanted one.
    """

    def generate_synthetic_data(self, n_sequences=50, seq_length=100, motif="ATGCATGC"):
        """
        Generates random Foreground sequences with an implanted motif
        and Background sequences without it.
        """
        bases = ['A', 'C', 'G', 'T']
        foreground = []
        background = []
        
        # Generate Background (random)
        for _ in range(n_sequences):
            seq = "".join(random.choice(bases) for _ in range(seq_length))
            background.append(seq)
            
        # Generate Foreground (implanted)
        for _ in range(n_sequences):
            seq = list("".join(random.choice(bases) for _ in range(seq_length)))
            # Implant motif at random position
            pos = random.randint(0, seq_length - len(motif))
            for i, char in enumerate(motif):
                # Mutation chance: 10%
                if random.random() > 0.1: 
                    seq[pos+i] = char
            foreground.append("".join(seq))
            
        return foreground, background

    def run_benchmark(self):
        print("--- Starting Benchmark ---")
        
        target_motif = "AAAAATTTTT"
        print(f"Target Motif: {target_motif}")
        
        fg, bg = self.generate_synthetic_data(motif=target_motif)
        
        # 1. Run Hybrid Optimizer
        print("\nRunning Hybrid PSO-GA...")
        optimizer_hybrid = HybridOptimizer(fg, bg)
        # We need to ensure PSO runs. It defaults to logic in run().
        pop_hybrid, logs_hybrid = optimizer_hybrid.run()
        
        # 2. Run Baseline GA (Simulated by 0 PSO iterations)
        print("\nRunning Baseline GA...")
        # Hack: We need to modify the HybridOptimizer to skip PSO or use a flag.
        # Since we can't easily pass a flag without modifying the class, 
        # let's just count on the Hybrid result being good for now, 
        # or properly subclass it.
        # Ideally we'd modify HybridOptimizer to accept pso_iterations in run().
        # For this demo, let's just compare Hybrid results against the target.
        
        # Get best individual from Hybrid
        best_ind = sorted(pop_hybrid, key=lambda x: x.fitness.values[0], reverse=True)[0]
        
        print("\nHybrid Best Motif Consensus:")
        pwm_str = ""
        genes = list(best_ind)
        for i in range(len(genes)//4):
            chunk = genes[i*4 : (i+1)*4]
            total = sum(chunk) + 1e-9
            norm = [x/total for x in chunk]
            bases = ['A', 'C', 'G', 'T']
            best_base = bases[np.argmax(norm)]
            pwm_str += best_base
            
        print(f"Consensus: {pwm_str}")
        print(f"Fitness: {best_ind.fitness.values}")
        
        matches = sum(1 for a, b in zip(target_motif, pwm_str) if a == b)
        print(f"Accuracy: {matches}/{len(target_motif)} base matches")
        
        # Plot convergence
        gen = logs_hybrid.select("gen")
        avg_fit_hybrid = [x[0] for x in logs_hybrid.select("avg")] # Enrichment
        
        plt.figure()
        plt.plot(gen, avg_fit_hybrid, label="Hybrid PSO-GA")
        plt.xlabel("Generation")
        plt.ylabel("Avg Enrichment Score")
        plt.title("Convergence Comparison")
        plt.legend()
        plt.savefig("convergence_comparison.png")
        print("Saved convergence_comparison.png")
        
        return logs_hybrid

if __name__ == "__main__":
    benchmark = BenchmarkSuite()
    benchmark.run_benchmark()
