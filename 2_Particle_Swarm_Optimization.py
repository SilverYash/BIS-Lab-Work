import random


# ---------------------------------------------------------------
# Particle Swarm Optimization for function optimization
# ---------------------------------------------------------------

def f(x):
    return x ** 2            # function to be optimized (minimize)


# define
N = 20                       # number of particles
c1 = 2.0                     # coefficient of personal best position
c2 = 2.0                     # coefficient of global best position
w = 0.7                      # inertia weight
Max_iters = 100              # max iterations
LOW, HIGH = -10, 10          # search range

particle_pos = []
particle_vel = []
pbest = []
gbest = None

# initialize parameters
for i in range(N):
    particle_pos.append(random.uniform(LOW, HIGH))       # random initial position
    particle_vel.append(random.uniform(-1, 1))           # random initial velocity
    pbest.append(particle_pos[i])

# initial gbest
tempgbest = gbest
for i in range(N):
    if tempgbest is None or f(pbest[i]) < f(tempgbest):
        tempgbest = pbest[i]
gbest = tempgbest

for i in range(Max_iters):
    # calculate pbest for each particle
    for j in range(N):
        if f(particle_pos[j]) < f(pbest[j]):
            pbest[j] = particle_pos[j]

    # update gbest
    tempgbest = gbest
    for j in range(N):
        if f(pbest[j]) < f(tempgbest):
            tempgbest = pbest[j]
    gbest = tempgbest

    r1 = random.random()     # random in range [0, 1]
    r2 = random.random()     # random in range [0, 1]

    # calculate velocity and update position of each particle
    for j in range(N):
        particle_vel[j] = (w * particle_vel[j]
                           + r1 * c1 * (pbest[j] - particle_pos[j])
                           + r2 * c2 * (gbest - particle_pos[j]))
        particle_pos[j] += particle_vel[j]

print("Global best position:", gbest, "Value:", f(gbest))
