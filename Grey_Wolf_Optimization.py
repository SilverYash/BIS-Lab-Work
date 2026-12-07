import math
import random

N_WOLVES = 20
MAX_IT = 200
BUDGET = 100000
D = 8                      # advertising channels

# Sample channel data
MIN = [2000] * D                                           # minimum spend
CAP = [30000, 20000, 35000, 15000, 25000, 30000, 20000, 25000]  # maximum spend
K = [140, 90, 180, 70, 120, 130, 85, 105]                  # channel strength
S = [5000, 3000, 8000, 2000, 4000, 6000, 2500, 3500]       # saturation level


def conversions(x):
    return sum(K[j] * math.log(1 + x[j] / S[j]) for j in range(D))


def cost(x):
    # negative because we maximise conversions
    return -conversions(x) + 1e6 * max(0, sum(x) - BUDGET)


def fix(x):
    x = [min(CAP[j], max(MIN[j], x[j])) for j in range(D)]
    total = sum(x)
    if total > BUDGET:
        # shrink only the amount above the minimum, so no channel goes below it
        scale = (BUDGET - sum(MIN)) / (total - sum(MIN))
        x = [MIN[j] + (x[j] - MIN[j]) * scale for j in range(D)]
    return x


def grey_wolf():
    wolves = [fix([random.uniform(MIN[j], CAP[j]) for j in range(D)])
              for _ in range(N_WOLVES)]

    print(f"{'Iter':>5} {'Conversions':>13}")

    for t in range(1, MAX_IT + 1):
        leaders = [w[:] for w in sorted(wolves, key=cost)[:3]]  # alpha, beta, delta
        a = 2 - 2 * t / MAX_IT

        for i in range(N_WOLVES):
            new = []
            for j in range(D):
                total = 0
                for leader in leaders:
                    r1, r2 = random.random(), random.random()
                    A = 2 * a * r1 - a
                    C = 2 * r2
                    total += leader[j] - A * abs(C * leader[j] - wolves[i][j])
                new.append(total / 3)
            wolves[i] = fix(new)

        if t == 1 or t in (25, 50, 100, 150, 200):
            print(f"{t:>5} {conversions(min(wolves, key=cost)):>13.2f}")

    return min(wolves, key=cost)


if __name__ == "__main__":
    best = grey_wolf()
    print("\nBudget per channel ($):", [round(v) for v in best])
    print("Total spend: $", round(sum(best)), sep="")
    print("Conversions:", round(conversions(best), 2))
