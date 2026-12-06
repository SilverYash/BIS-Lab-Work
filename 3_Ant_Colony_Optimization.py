import math
import random


# ---------------------------------------------------------------
# Ant Colony Optimization (Travelling Salesman Problem)
# ---------------------------------------------------------------

def ant_colony(cities, num_ants, num_iterations, alpha, beta, rho, Q, initial_pheromone):
    # SETUP
    n = len(cities)                                              # number of cities
    distance = [[math.dist(cities[i], cities[j]) for j in range(n)] for i in range(n)]
    heuristic = [[(1 / distance[i][j]) if i != j else 0 for j in range(n)] for i in range(n)]
    pheromone = [[initial_pheromone if i != j else 0 for j in range(n)] for i in range(n)]
    best_tour = None
    best_length = float("inf")

    # Repeat for iteration = 1 to num_iterations
    for iteration in range(num_iterations):
        all_tours = []

        # for each ant in 1 .. num_ants
        for ant in range(num_ants):
            start = random.randrange(n)                          # start = random city
            tour = [start]
            unvisited = [c for c in range(n) if c != start]

            # while unvisited is not empty
            while unvisited:
                current = tour[-1]                               # last city in tour
                weight = {}
                for j in unvisited:
                    weight[j] = (pheromone[current][j] ** alpha) * (heuristic[current][j] ** beta)
                total = sum(weight.values())
                probability = [weight[j] / total for j in unvisited]

                # next = pick a city from unvisited using probability
                nxt = random.choices(unvisited, weights=probability, k=1)[0]
                tour.append(nxt)
                unvisited.remove(nxt)

            # tour_length = total distance of tour, including return to the start
            tour_length = 0
            for k in range(n):
                tour_length += distance[tour[k]][tour[(k + 1) % n]]
            all_tours.append((tour, tour_length))

            if tour_length <= best_length:
                best_length = tour_length
                best_tour = tour

        # Evaporation: pheromone[i][j] = (1 - rho) * pheromone[i][j]
        for i in range(n):
            for j in range(n):
                pheromone[i][j] = (1 - rho) * pheromone[i][j]

        # Deposit
        for tour, length in all_tours:
            for k in range(n):
                i, j = tour[k], tour[(k + 1) % n]
                pheromone[i][j] += Q / length
                pheromone[j][i] += Q / length                    # symmetric TSP

    return best_tour, best_length


n = int(input("Enter number of cities: "))
cities = []
for i in range(n):
    text = input("Enter coordinates of city %d: " % (i + 1))
    x, y = map(float, text.replace(",", " ").split())
    cities.append((x, y))

best_tour, best_length = ant_colony(cities, num_ants=10, num_iterations=100,
                                    alpha=1, beta=2, rho=0.5, Q=100, initial_pheromone=1.0)

print("Best route:")
print(" -> ".join(str(c + 1) for c in best_tour + [best_tour[0]]))
print("Best length:", round(best_length, 4))
