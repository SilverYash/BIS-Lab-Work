import random

random.seed(42)

# ---------- Problem data (sample values) ----------
N_EXAMS, N_STUDENTS, EXAMS_PER_STUDENT = 18, 170, 3
N_DAYS, SLOTS_PER_DAY = 4, 4
N_SLOTS = N_DAYS * SLOTS_PER_DAY
CAPACITY = [30, 50, 80, 120]            # rooms R0..R3

enrolment = [random.sample(range(N_EXAMS), EXAMS_PER_STUDENT)
             for _ in range(N_STUDENTS)]

size = [0] * N_EXAMS                                # students in exam e
shared = [[0] * N_EXAMS for _ in range(N_EXAMS)]    # students taking both
for exams in enrolment:
    for e in exams:
        size[e] += 1
        for f in exams:
            if e != f:
                shared[e][f] += 1

# ---------- Penalty weights ----------
HARD = 1000          # student clash or room too small
BACK_TO_BACK = 3     # consecutive slots on the same day
SAME_DAY = 1         # same day, not consecutive

# ---------- ACO parameters ----------
N_ANTS, N_ITERS = 20, 100
ALPHA, BETA, RHO, Q, TAU0 = 1.0, 3.0, 0.1, 100.0, 1.0


def unary_penalty(e, t, r):
    return HARD * max(0, size[e] - CAPACITY[r])


def pair_type(t1, t2):
    if t1 == t2:
        return "clash"
    if t1 // SLOTS_PER_DAY != t2 // SLOTS_PER_DAY:
        return None
    return "back_to_back" if abs(t1 - t2) == 1 else "same_day"


def pair_penalty(t1, t2):
    weights = {"clash": HARD, "back_to_back": BACK_TO_BACK,
               "same_day": SAME_DAY, None: 0}
    return weights[pair_type(t1, t2)]


def cost(timetable):
    total = sum(unary_penalty(e, t, r) for e, (t, r) in timetable.items())
    for e in timetable:
        for f in timetable:
            if e < f:
                total += shared[e][f] * pair_penalty(timetable[e][0],
                                                     timetable[f][0])
    return total


def breakdown(timetable):
    result = {"student_clashes": 0, "capacity_violations": 0,
              "back_to_back": 0, "same_day": 0}
    for e, (t, r) in timetable.items():
        if size[e] > CAPACITY[r]:
            result["capacity_violations"] += 1
        for f, (t2, _) in timetable.items():
            if e < f:
                kind = pair_type(t, t2)
                if kind:
                    key = "student_clashes" if kind == "clash" else kind
                    result[key] += shared[e][f]
    return result


def build_timetable(order, tau):
    timetable, used = {}, set()
    for e in order:
        candidates = [(t, r) for t in range(N_SLOTS)
                      for r in range(len(CAPACITY))
                      if (t, r) not in used and size[e] <= CAPACITY[r]]
        if not candidates:
            raise ValueError(f"No free room can hold exam E{e}")

        weights = []
        for t, r in candidates:
            c = unary_penalty(e, t, r)
            for f, (t2, _) in timetable.items():
                c += shared[e][f] * pair_penalty(t, t2)
            eta = 1 / (1 + c)
            weights.append(tau[e][t][r] ** ALPHA * eta ** BETA)

        # roulette wheel selection
        t, r = random.choices(candidates, weights=weights)[0]
        timetable[e] = (t, r)
        used.add((t, r))
    return timetable


def aco():
    tau = [[[TAU0] * len(CAPACITY) for _ in range(N_SLOTS)]
           for _ in range(N_EXAMS)]
    # hardest exams first (most conflicts)
    order = sorted(range(N_EXAMS), key=lambda e: sum(shared[e]), reverse=True)
    best_solution, best_cost = None, float("inf")

    for iteration in range(1, N_ITERS + 1):
        solutions = []
        for _ in range(N_ANTS):
            timetable = build_timetable(order, tau)
            c = cost(timetable)
            solutions.append((timetable, c))
            if c < best_cost:
                best_solution, best_cost = timetable, c

        # evaporation
        for e in range(N_EXAMS):
            for t in range(N_SLOTS):
                for r in range(len(CAPACITY)):
                    tau[e][t][r] *= (1 - RHO)

        # deposit by all ants, then extra for the best solution
        for timetable, c in solutions:
            for e, (t, r) in timetable.items():
                tau[e][t][r] += Q / (1 + c)
        for e, (t, r) in best_solution.items():
            tau[e][t][r] += 2 * Q / (1 + best_cost)

        if iteration == 1 or iteration % 10 == 0:
            print(f"Iter {iteration:>3} | best cost = {best_cost}")

    return best_solution, best_cost


if __name__ == "__main__":
    solution, best = aco()
    print("\nBest cost:", best)
    print("Breakdown:", breakdown(solution))
    print(f"\n{'Day':<5}{'Slot':<6}{'Room(cap)':<12}Exam(size)")
    for e, (t, r) in sorted(solution.items(), key=lambda item: item[1]):
        day, slot = divmod(t, SLOTS_PER_DAY)
        room = f"R{r}({CAPACITY[r]})"
        print(f"{day + 1:<5}{slot + 1:<6}{room:<12}E{e}({size[e]})")
