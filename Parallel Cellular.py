import random

N_JOBS, N_MACHINES = 12, 4
ROWS, COLS = 5, 5
MAX_IT = 100
PM = 0.2

# Sample data (fixed seed, so the problem is the same on every run)
data = random.Random(1)
P = [[data.randint(5, 25) for _ in range(N_MACHINES)] for _ in range(N_JOBS)]
SU = [[0 if a == b else data.randint(2, 10) for b in range(N_JOBS)]
      for a in range(N_JOBS)]


def makespan(x):
    C = [[0] * N_MACHINES for _ in range(N_JOBS)]
    for i, job in enumerate(x):
        for m in range(N_MACHINES):
            machine_ready = C[i - 1][m] + SU[x[i - 1]][job] if i > 0 else 0
            job_ready = C[i][m - 1] if m > 0 else 0
            C[i][m] = max(machine_ready, job_ready) + P[job][m]
    return C[-1][-1]


def neighbours(r, c):
    # up, down, left, right with wraparound
    return [((r - 1) % ROWS, c), ((r + 1) % ROWS, c),
            (r, (c - 1) % COLS), (r, (c + 1) % COLS)]


def order_crossover(p1, p2):
    a, b = sorted(random.sample(range(N_JOBS), 2))
    middle = p1[a:b + 1]
    rest = [job for job in p2 if job not in middle]
    return rest[:a] + middle + rest[a:]


def cellular_algorithm():
    cells = [(r, c) for r in range(ROWS) for c in range(COLS)]
    x = {cell: random.sample(range(N_JOBS), N_JOBS) for cell in cells}
    f = {cell: makespan(x[cell]) for cell in cells}

    def report(t):
        average = sum(f.values()) / len(cells)
        print(f"{t:>5} {min(f.values()):>15} {average:>15.1f}")

    print(f"{'Iter':>5} {'Best makespan':>15} {'Avg makespan':>15}")
    report(0)

    for t in range(1, MAX_IT + 1):
        y, g = {}, {}
        # all cells read the old grid, so they update as if in parallel
        for cell in cells:
            best_neighbour = min(neighbours(*cell), key=lambda n: f[n])
            child = order_crossover(x[cell], x[best_neighbour])
            if random.random() < PM:
                i, j = random.sample(range(N_JOBS), 2)
                child[i], child[j] = child[j], child[i]
            y[cell], g[cell] = child, makespan(child)

        for cell in cells:
            if g[cell] < f[cell]:
                x[cell], f[cell] = y[cell], g[cell]

        if t in (1, 10, 25, 50, 75, 100):
            report(t)

    best = min(cells, key=lambda cell: f[cell])
    return x[best], f[best]


if __name__ == "__main__":
    sequence, value = cellular_algorithm()
    print("\nBest job sequence:", [job + 1 for job in sequence])
    print("Makespan:", value)
