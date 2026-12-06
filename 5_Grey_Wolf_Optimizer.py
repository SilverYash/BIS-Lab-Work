import random


# ---------------------------------------------------------------
# Grey Wolf Optimizer  GWO(f, N, T, lb, ub, dim)
# ---------------------------------------------------------------

def f(x):
    return sum(v ** 2 for v in x)       # sphere function (minimize)


def GWO(f, N, T, lb, ub, dim):
    # initialize wolves X[i] randomly in [lb, ub], i = 1..N
    X = [[random.uniform(lb, ub) for _ in range(dim)] for _ in range(N)]
    fit = [0.0] * N
    alpha = beta = delta = None

    for t in range(1, T + 1):
        # for each wolf i: clip and evaluate fitness
        for i in range(N):
            X[i] = [min(max(v, lb), ub) for v in X[i]]
            fit[i] = f(X[i])

        # Alpha, Beta, Delta = three best wolves by fit
        order = sorted(range(N), key=lambda k: fit[k])
        alpha, beta, delta = X[order[0]][:], X[order[1]][:], X[order[2]][:]

        a = 2 - 2 * t / T               # a decreases from 2 to 0: wolves explore less, exploit more

        # for each wolf i
        for i in range(N):
            candidates = []
            for L in (alpha, beta, delta):
                new_pos = []
                for d in range(dim):
                    r1, r2 = random.random(), random.random()
                    A = 2 * a * r1 - a             # for control of wolf movement
                    C = 2 * r2                     # to exaggerate leader's importance
                    D = abs(C * L[d] - X[i][d])    # distance from leader to wolf
                    new_pos.append(L[d] - A * D)   # calculate new position
                candidates.append(new_pos)
            X1, X2, X3 = candidates
            X[i] = [(X1[d] + X2[d] + X3[d]) / 3 for d in range(dim)]

    return alpha, f(alpha)


best_position, best_value = GWO(f, N=20, T=100, lb=-10, ub=10, dim=5)
print("Alpha position:", [round(v, 6) for v in best_position])
print("f(Alpha)      :", best_value)
