import random

X = [1, 2, 3, 4, 5]          # area
Y = [3, 8, 15, 24, 35]       # price in lakhs (true relation: x^2 + 2x)

POP_SIZE = 100
MAX_GEN = 100
PC = 0.7                     # crossover rate
PM = 0.05                    # mutation rate per gene

OPERATORS = ["+", "-", "*", "/"]
TERMINALS = ["x", "1", "2"]
HEAD = 7
TAIL = HEAD + 1              # guarantees every chromosome is a valid expression
LENGTH = HEAD + TAIL


def random_gene(position):
    if position < HEAD:
        return random.choice(OPERATORS + TERMINALS)
    return random.choice(TERMINALS)


def express(chromosome):
    """Build the expression tree level by level (Karva notation)."""
    root = [chromosome[0]]
    queue, next_gene = [root], 1
    for node in queue:                 # the queue grows while we loop
        if node[0] in OPERATORS:
            for _ in range(2):
                child = [chromosome[next_gene]]
                next_gene += 1
                node.append(child)
                queue.append(child)
    return root


def evaluate(node, x):
    if node[0] == "x":
        return x
    if node[0] not in OPERATORS:
        return float(node[0])
    a, b = evaluate(node[1], x), evaluate(node[2], x)
    if node[0] == "+":
        return a + b
    if node[0] == "-":
        return a - b
    if node[0] == "*":
        return a * b
    return a / b if b != 0 else 1.0    # safe division


def to_string(node):
    if node[0] not in OPERATORS:
        return node[0]
    return f"({to_string(node[1])} {node[0]} {to_string(node[2])})"


def mse(chromosome):
    tree = express(chromosome)
    return sum((evaluate(tree, x) - y) ** 2 for x, y in zip(X, Y)) / len(X)


def fitness(chromosome):
    return 1 / (1 + mse(chromosome))


def tournament(population):
    return max(random.sample(population, 3), key=fitness)


def crossover(p1, p2):
    point = random.randint(1, LENGTH - 1)
    return p1[:point] + p2[point:]


def mutate(chromosome):
    return [random_gene(i) if random.random() < PM else gene
            for i, gene in enumerate(chromosome)]


def gea():
    population = [[random_gene(i) for i in range(LENGTH)]
                  for _ in range(POP_SIZE)]
    best = max(population, key=fitness)

    print(f"{'Gen':>4}  {'MSE':>8}  Best expression")

    for gen in range(1, MAX_GEN + 1):
        new_population = [best[:]]             # keep the best (elitism)
        while len(new_population) < POP_SIZE:
            p1, p2 = tournament(population), tournament(population)
            child = crossover(p1, p2) if random.random() < PC else p1[:]
            new_population.append(mutate(child))
        population = new_population
        best = max(population, key=fitness)

        if gen in (1, 10, 25, 40) or gen % 50 == 0 or mse(best) == 0:
            print(f"{gen:>4}  {mse(best):>8.2f}  {to_string(express(best))}")
        if mse(best) == 0:
            break

    return best


if __name__ == "__main__":
    solution = gea()
    print("\nBest expression:", to_string(express(solution)))
    print("MSE:", round(mse(solution), 4))
    print("Best fitness:", round(fitness(solution), 4))
