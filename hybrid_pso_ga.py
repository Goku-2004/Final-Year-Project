import random
import numpy as np
from deap import base, creator, tools, algorithms
from objectives import MotifObjectives

# --- configuration ---
MOTIF_LENGTH = 10
POPULATION_SIZE = 100
GENERATIONS = 30
PSO_ITERATIONS = 5

class MotifCandidate:
    """
    Represents a candidate motif (sequences of weights or a consensus string).
    Here we use a list of floats representing a flattened PWM (4 values per position).
    """
    def __init__(self, length=MOTIF_LENGTH):
        self.length = length
        # Initialize random PWM: 4 values per position * length
        self.genes = [random.random() for _ in range(length * 4)] 
        self.fitness = None

    def to_pwm(self):
        """Converts flat genes list to list of dicts (normalized PWM)."""
        pwm = []
        for i in range(self.length):
            chunk = self.genes[i*4 : (i+1)*4]
            total = sum(chunk) + 1e-9
            norm = [x/total for x in chunk]
            pwm.append({'A': norm[0], 'C': norm[1], 'G': norm[2], 'T': norm[3]})
        return pwm

class BBPsoParticle:
    """
    Improved Bare-Bones PSO Particle.
    Does not use velocity; updates position based on Gaussian sampling 
    between personal best (pbest) and global best (gbest).
    """
    def __init__(self, candidate):
        self.position = np.array(candidate)
        self.pbest = self.position.copy()
        self.fitness = -float('inf') # simplified scalar fitness for PSO step

    def update(self, gbest_position):
        """
        Update position using BBPSO logic: 
        New Pos = Gaussian(mean=(pbest + gbest)/2, std=|pbest - gbest|)
        """
        mean = (self.pbest + gbest_position) / 2
        sigma = np.abs(self.pbest - gbest_position)
        self.position = np.random.normal(mean, sigma + 1e-6)
        
        # Clip to [0, 1] as they are PWM weights
        self.position = np.clip(self.position, 0, 1)

class HybridOptimizer:
    @staticmethod
    def checkBounds(min, max):
        def decorator(func):
            def wrapper(*args, **kargs):
                offspring = func(*args, **kargs)
                for child in offspring:
                    for i in range(len(child)):
                        if child[i] > max:
                            child[i] = max
                        elif child[i] < min:
                            child[i] = min
                return offspring
            return wrapper
        return decorator

    def __init__(self, foreground_seqs, background_seqs):
        self.objectives = MotifObjectives(foreground_seqs, background_seqs)
        
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0, 1.0, 1.0))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)

        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_float", random.random)
        self.toolbox.register("individual", tools.initRepeat, creator.Individual, 
                              self.toolbox.attr_float, n=MOTIF_LENGTH*4)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
        self.toolbox.register("evaluate", self._evaluate_wrapper)
        self.toolbox.register("mate", tools.cxTwoPoint)
        self.toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.1)
        self.toolbox.decorate("mutate", self.checkBounds(0.0, 1.0))
        self.toolbox.decorate("mate", self.checkBounds(0.0, 1.0))
        
        # NSGA-II selection for multi-objective
        self.toolbox.register("select", tools.selNSGA2) 

    def _evaluate_wrapper(self, individual):
        genes = list(individual)
        # Safety clip to ensure no negative values reach objectives
        genes = [max(0.0, min(1.0, x)) for x in genes]
        pwm = []
        for i in range(MOTIF_LENGTH):
            chunk = genes[i*4 : (i+1)*4]
            total = sum(chunk) + 1e-9
            norm = [x/total for x in chunk]
            pwm.append({'A': norm[0], 'C': norm[1], 'G': norm[2], 'T': norm[3]})
            
        return self.objectives.evaluate(pwm)

    def run(self):
        """
        Orchestrate the Hybrid Loop: GA -> PSO refinement -> GA
        """
        pop = self.toolbox.population(n=POPULATION_SIZE)
        
        # Initial evaluation
        invalid_ind = [ind for ind in pop if not ind.fitness.valid]
        fitnesses = map(self.toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
            
        # Assign Crowding Distance for NSGA-II selection
        pop = self.toolbox.select(pop, len(pop))

        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean, axis=0)
        stats.register("max", np.max, axis=0)
        
        logbook = tools.Logbook()
        
        for gen in range(GENERATIONS):
            # 1. Genetic Algorithm Step
            offspring = algorithms.varAnd(pop, self.toolbox, cxpb=0.7, mutpb=0.3)
            
            # Evaluate offspring
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
                
            # Select best for next generation (NSGA-II)
            pop = self.toolbox.select(pop + offspring, POPULATION_SIZE)
            
            # 2. PSO Refinement Step (Hybrid Novelty)
            # Pick top 20% of population to refine
            top_n = int(POPULATION_SIZE * 0.2)
            # Simple sorting by sum of objectives for PSO picking
            pop.sort(key=lambda x: sum(x.fitness.values), reverse=True)
            top_candidates = pop[:top_n]
            
            # Global best for PSO is the single best individual based on weighted sum
            gbest = max(top_candidates, key=lambda x: sum(x.fitness.values))
            gbest_pos = np.array(gbest)
            
            for ind in top_candidates:
                # Treat individual as a particle
                particle = BBPsoParticle(ind)
                particle.pbest = np.array(ind) # Current pos is pbest
                
                # Perform a few steps of PSO
                for _ in range(PSO_ITERATIONS):
                    particle.update(gbest_pos)
                
                # Update the individual's genes
                # ind is a list-like object (DEAP Individual), so we can assign to indices
                for i in range(len(ind)):
                     ind[i] = particle.position[i]
                
                # Invalidate fitness so it gets re-evaluated next gen (or now)
                del ind.fitness.values
                
            # Re-evaluate refined individuals
            refined_ind = [ind for ind in pop if not ind.fitness.valid]
            if refined_ind:
                fitnesses = map(self.toolbox.evaluate, refined_ind)
                for ind, fit in zip(refined_ind, fitnesses):
                    ind.fitness.values = fit

            record = stats.compile(pop)
            logbook.record(gen=gen, **record)
            print(f"Gen {gen}: {record}")
            
        return pop, logbook

if __name__ == "__main__":
    # Simple test with dummy data
    fg = ["ATGCATGCAT", "ATGCGGGGGG", "CCCCCCATGC"]
    bg = ["GGGGGGGGGG", "TTTTTTTTTT", "CCCCCCCCCC"]
    
    optimizer = HybridOptimizer(fg, bg)
    result_pop, logs = optimizer.run()
    
    best = result_pop[0]
    print("Best Individual (Weights):", best[:10])
    print("Fitness:", best.fitness.values)
