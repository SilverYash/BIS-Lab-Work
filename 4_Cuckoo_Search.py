import math
import random


# ---------------------------------------------------------------
# Cuckoo Search with Levy flights
# ---------------------------------------------------------------

def levy_step(dim, beta):
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    step = []
    for d in range(dim):
        u = random.gauss(0, sigma)
        v = random.gauss(0, 1)
        step.append(u / abs(v) ** (1 / beta))
    return step


def cuckoo_search(f, dim, low, high, n, pa, max_iter, alpha):
    nest = [[random.uniform(low, high) for _ in range(dim)] for _ in range(n)]
    initial_nests = [row[:] for row in nest]
    fit = [f(nest[i]) for i in range(n)]
    best = nest[fit.index(min(fit))][:]
    best_iter = 0

    for it in range(1, max_iter + 1):
        for i in range(n):
            step = levy_step(dim, 1.5)
            new = [nest[i][d] + alpha * step[d] * (nest[i][d] - best[d]) for d in range(dim)]
            new = [min(max(v, low), high) for v in new]          # clip new to [low, high]
            j = random.randrange(n)                              # random nest index
            if f(new) < fit[j]:
                nest[j] = new
                fit[j] = f(new)

        # sort nests by fitness (worst, ..., best) and replace the worst pa * n nests
        order = sorted(range(n), key=lambda k: fit[k], reverse=True)
        for k in order[:int(pa * n)]:
            nest[k] = [random.uniform(low, high) for _ in range(dim)]
            fit[k] = f(nest[k])

        lowest = min(range(n), key=lambda k: fit[k])
        if fit[lowest] < f(best):
            best = nest[lowest][:]
            best_iter = it

    return best, f(best), best_iter, initial_nests


# function to optimize: f(x) = x^2 (maximize), so the cuckoo search minimizes -f(x)
def objective(x):
    return -sum(v ** 2 for v in x)


best, best_value, best_iter, initial_nests = cuckoo_search(
    objective, dim=1, low=-10, high=10, n=10, pa=0.25, max_iter=200, alpha=0.5)

print("Function to optimize: f(x) = x^2 (maximize)")
print("These are the initial random positions:")
print([round(nest[0], 3) for nest in initial_nests])
print("Best x =", round(best[0], 4))
print("Best f(x) =", round(-best_value, 4))
print("Total iterations:", 200)
print("Best found at iteration:", best_iter)
