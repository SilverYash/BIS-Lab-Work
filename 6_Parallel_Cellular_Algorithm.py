import numpy as np


# ---------------------------------------------------------------
# Parallel Cellular Optimization
# Every cell of the grid is updated at the same time (vectorized with numpy),
# using the best cell of its Moore neighbourhood (8 neighbours, wrap-around edges)
# ---------------------------------------------------------------

def F(x):
    return np.sum(x ** 2, axis=-1)           # sum(x[i]^2 for i in 1..D)


D = 5                                          # problem dimension
GRID_ROWS, GRID_COLS = 10, 10
MAX_ITER = 100
TOLERANCE = 1e-6
LOW, HIGH = -10.0, 10.0
MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# for each cell (r, c) in grid: position = random point in search space, fitness = None
position = np.random.uniform(LOW, HIGH, (GRID_ROWS, GRID_COLS, D))
fitness = np.full((GRID_ROWS, GRID_COLS), np.nan)
best_position = None
best_fitness = None

for iteration in range(1, MAX_ITER + 1):
    # parallel for each cell (r, c): evaluate fitness
    fitness = F(position)
    r, c = np.unravel_index(np.argmin(fitness), fitness.shape)
    if best_fitness is None or fitness[r, c] < best_fitness:
        best_fitness = fitness[r, c]
        best_position = position[r, c].copy()          # best = copy(cell)

    # parallel for each cell (r, c): get neighbors and find the best neighbor
    nb_fit = np.stack([np.roll(fitness, shift, axis=(0, 1)) for shift in MOORE])
    nb_pos = np.stack([np.roll(position, shift, axis=(0, 1)) for shift in MOORE])
    idx = np.argmin(nb_fit, axis=0)                    # index of best neighbor for every cell
    best_neighbor = np.take_along_axis(nb_pos, idx[None, :, :, None], axis=0)[0]

    # new_grid[r][c].position = cell.position + rand * (best_neighbor.position - cell.position)
    #                           + small random mutation
    rand = np.random.rand(GRID_ROWS, GRID_COLS, 1)
    mutation = np.random.normal(0, 0.5 * (1 - iteration / MAX_ITER) ** 2, position.shape)
    new_position = position + rand * (best_neighbor - position) + mutation

    # sync barrier: cell grid = new grid
    position = np.clip(new_position, LOW, HIGH)

    if best_fitness < TOLERANCE:
        break

print("Best position:", np.round(best_position, 6))
print("Best fitness :", best_fitness)
print("Iterations   :", iteration)
