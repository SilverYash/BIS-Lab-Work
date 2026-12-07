import math
import random

# Problem settings
n = 10                  # dimensions
lo, hi = -5.12, 5.12    # variable bounds
N = 30                  # swarm size
max_fe = 5000           # maximum function evaluations
tol = 1e-4              # target tolerance

# PSO coefficients (standard constriction values)
w = 0.7298
c1 = c2 = 1.49618


def rastrigin(x):
    return 10 * len(x) + sum(v * v - 10 * math.cos(2 * math.pi * v) for v in x)


def pso():
    vmax = (hi - lo) * 0.1
    x = [[random.uniform(lo, hi) for _ in range(n)] for _ in range(N)]
    v = [[random.uniform(-vmax, vmax) for _ in range(n)] for _ in range(N)]
    pb = [xi[:] for xi in x]                 # personal best positions
    pf = [rastrigin(xi) for xi in x]         # personal best values
    fe = N

    best = min(range(N), key=lambda i: pf[i])
    gb, gf = pb[best][:], pf[best]

    iteration = 0
    print(f"{'Iter':>5} {'FE':>6} {'Best':>12}")

    while fe < max_fe and gf > tol:
        iteration += 1
        for i in range(N):
            if fe >= max_fe:
                break
            for d in range(n):
                r1, r2 = random.random(), random.random()
                v[i][d] = (w * v[i][d]
                           + c1 * r1 * (pb[i][d] - x[i][d])
                           + c2 * r2 * (gb[d] - x[i][d]))
                x[i][d] = min(hi, max(lo, x[i][d] + v[i][d]))

            f = rastrigin(x[i])
            fe += 1

            if f < pf[i]:
                pb[i], pf[i] = x[i][:], f
            if pf[i] < gf:
                gb, gf = pb[i][:], pf[i]

        if iteration == 1 or iteration % 25 == 0:
            print(f"{iteration:>5} {fe:>6} {gf:>12.4f}")

    return gb, gf, fe


if __name__ == "__main__":
    position, value, evaluations = pso()
    print("\nBest position:", [round(p, 4) for p in position])
    print("Best value:", round(value, 6))
    print("Evaluations used:", evaluations)
    print("Tolerance reached:", "Yes" if value <= tol else "No")
