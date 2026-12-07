import math
import random

N_NESTS = 25
PA = 0.25            # fraction of nests abandoned
MAX_IT = 500
ALPHA = 0.5          # step size
LEVY_BETA = 1.5
NOISE = 0.005        # small random step, added to the Levy flight

# x = [Ts, Th, R, L]
LO = [0.0625, 0.0625, 10.0, 10.0]
HI = [6.1875, 6.1875, 200.0, 200.0]


def cost(x):
    Ts, Th, R, L = x
    c = (0.6224 * Ts * R * L
         + 1.7781 * Th * R ** 2
         + 3.1661 * Ts ** 2 * L
         + 19.84 * Ts ** 2 * R)

    constraints = [
        -Ts + 0.0193 * R,
        -Th + 0.00954 * R,
        -math.pi * R ** 2 * L - (4 / 3) * math.pi * R ** 3 + 1296000,
        L - 240,
    ]
    for g in constraints:
        if g > 0:
            c += 1e6 * g
    return c


def levy():
    b = LEVY_BETA
    sigma_u = ((math.gamma(1 + b) * math.sin(math.pi * b / 2))
               / (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)
    u = random.gauss(0, sigma_u)
    v = random.gauss(0, 1)
    return u / abs(v) ** (1 / b)


def clamp(x):
    return [min(HI[d], max(LO[d], x[d])) for d in range(4)]


def cuckoo_search():
    x = [[random.uniform(LO[d], HI[d]) for d in range(4)]
         for _ in range(N_NESTS)]
    f = [cost(nest) for nest in x]
    best = min(range(N_NESTS), key=lambda i: f[i])
    gb, gf = x[best][:], f[best]

    print(f"{'Iter':>5} {'Best cost':>14}")

    for t in range(1, MAX_IT + 1):
        # Levy flights
        for i in range(N_NESTS):
            # the small random term keeps the nests from becoming identical
            new = clamp([x[i][d] + ALPHA * levy() * (x[i][d] - gb[d])
                         + NOISE * (HI[d] - LO[d]) * random.gauss(0, 1)
                         for d in range(4)])
            j = random.randrange(N_NESTS)
            new_cost = cost(new)
            if new_cost < f[j]:
                x[j], f[j] = new, new_cost

        # Abandon some nests
        for i in range(N_NESTS):
            if random.random() < PA:
                p, q = random.sample(range(N_NESTS), 2)
                step = random.random()
                new = clamp([x[i][d] + step * (x[p][d] - x[q][d])
                             for d in range(4)])
                new_cost = cost(new)
                if new_cost < f[i]:
                    x[i], f[i] = new, new_cost

        best = min(range(N_NESTS), key=lambda i: f[i])
        gb, gf = x[best][:], f[best]

        if t == 1 or t in (50, 100, 200, 300, 400, 500):
            print(f"{t:>5} {gf:>14.4f}")

    return gb, gf


if __name__ == "__main__":
    solution, value = cuckoo_search()
    print("\nBest [Ts, Th, R, L]:", [round(v, 4) for v in solution])
    print("Best cost:", round(value, 4))
