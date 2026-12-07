import random

# Labour cost of one employee in each shift (assumed values)
SHIFT_NAMES = ["Morning", "Afternoon", "Night"]
SHIFT_COSTS = [100, 120, 150]
PENALTY = 500          # cost for each missing employee in a shift
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1


def calculate_cost(schedule, num_shifts):
    # schedule[i] is the shift given to employee i
    required = max(1, len(schedule) // num_shifts)
    cost = sum(SHIFT_COSTS[shift] for shift in schedule)
    for shift in range(num_shifts):
        shortage = required - schedule.count(shift)
        if shortage > 0:
            cost += PENALTY * shortage
    return cost


def select_best_schedules(population, fitness):
    ranked = sorted(range(len(population)), key=lambda i: fitness[i], reverse=True)
    count = max(2, len(population) // 2)
    return [population[i] for i in ranked[:count]]


def crossover(p1, p2):
    if len(p1) < 2:
        return p1[:]
    point = random.randint(1, len(p1) - 1)
    return p1[:point] + p2[point:]


def mutate(child, num_shifts):
    employee = random.randrange(len(child))
    child[employee] = random.randrange(num_shifts)
    return child


def genetic_algorithm(num_employees, num_shifts, population_size, num_generations):
    population = [[random.randrange(num_shifts) for _ in range(num_employees)]
                  for _ in range(population_size)]
    best_schedule = None
    best_cost = float("inf")

    for generation in range(num_generations):
        fitness = [1 / (1 + calculate_cost(s, num_shifts)) for s in population]
        parents = select_best_schedules(population, fitness)
        offspring = []

        while len(offspring) < population_size:
            p1, p2 = random.sample(parents, 2)
            if random.random() < CROSSOVER_RATE:
                child = crossover(p1, p2)
            else:
                child = p1[:]
            if random.random() < MUTATION_RATE:
                child = mutate(child, num_shifts)
            offspring.append(child)

        population = offspring

        current = min(population, key=lambda s: calculate_cost(s, num_shifts))
        current_cost = calculate_cost(current, num_shifts)
        if current_cost < best_cost:
            best_schedule = current[:]
            best_cost = current_cost

    return best_schedule, best_cost


def main():
    num_employees = int(input("Enter number of employees: "))
    num_shifts = int(input("Enter number of shifts (1-3): "))
    population_size = int(input("Enter population size: "))
    num_generations = int(input("Enter generations: "))

    if (num_employees < 1 or not 1 <= num_shifts <= 3
            or population_size < 2 or num_generations < 1):
        print("Invalid input")
        return

    schedule, cost = genetic_algorithm(num_employees, num_shifts,
                                       population_size, num_generations)

    print("\nOptimized Schedule")
    for i, shift in enumerate(schedule, start=1):
        print(f"Employee {i}: {SHIFT_NAMES[shift]}")
    print("Best cost:", cost)


if __name__ == "__main__":
    main()
