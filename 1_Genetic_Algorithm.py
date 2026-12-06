import random

# ---------------------------------------------------------------
# Genetic Algorithm for optimization problem
# Chromosome = binary string; its decoded integer value is f(x)
# ---------------------------------------------------------------

# i) Define the function f(x) to be optimized
CHROMOSOME_LENGTH = 10


def decode(individual):
    """Convert the binary chromosome into an integer."""
    return int("".join(map(str, individual)), 2)


def f(individual, target=None):
    """Fitness: the decoded value (maximize), or closeness to a target value."""
    value = decode(individual)
    if target is None:
        return value
    return -abs(value - target)


# ii) Initialize parameters
population_size = 20
crossover_rate = 0.8
mutation_rate = 0.01
no_of_generations = 50

target_text = input("Enter the target value (press Enter to maximize): ").strip()
target = int(target_text) if target_text else None

# iii) Create the initial generation
population = []
for i in range(population_size):
    population.append([random.randint(0, 1) for _ in range(CHROMOSOME_LENGTH)])

# iv) Best solution = Null
best_solution = None
best_fitness = None

# v) For 1 to no. of generations
for generation in range(no_of_generations):
    new_population = []

    # a) Selecting and evaluating fitness
    fitness = []
    for person in population:
        fitness.append(f(person, target))

    # best solution = fittest individual till that generation
    gen_best = max(range(population_size), key=lambda k: fitness[k])
    if best_fitness is None or fitness[gen_best] > best_fitness:
        best_fitness = fitness[gen_best]
        best_solution = population[gen_best][:]

    # b) Select pairs from population based on fitness and put them in the parents pool
    low = min(fitness)
    weights = [fit - low + 1 for fit in fitness]          # shift so all weights are positive
    parents_pool = random.choices(population, weights=weights, k=population_size)

    # for pairs in parents pool
    for k in range(0, population_size, 2):
        parent1 = parents_pool[k]
        parent2 = parents_pool[k + 1]

        # // Crossover
        if random.random() <= crossover_rate:
            point = random.randint(1, CHROMOSOME_LENGTH - 1)
            child1 = parent1[:point] + parent2[point:]     # parent 1 head + parent 2 tail
            child2 = parent2[:point] + parent1[point:]     # parent 2 head + parent 1 tail
        else:
            child1 = parent1[:]
            child2 = parent2[:]

        # // Mutation
        for g in range(CHROMOSOME_LENGTH):
            if random.random() <= mutation_rate:
                child1[g] = 1 - child1[g]                  # flip that gene
        for g in range(CHROMOSOME_LENGTH):
            if random.random() <= mutation_rate:
                child2[g] = 1 - child2[g]                  # flip that gene

        # Append child 1 and child 2 to new population
        new_population.append(child1)
        new_population.append(child2)

    population = new_population

# vi) Output the best solution
print("Best solution :", "".join(map(str, best_solution)))
print("Decoded value :", decode(best_solution))
