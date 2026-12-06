


import numpy as np


class GreyWolfOptimizer:
    """Grey Wolf Optimizer (GWO) Implementation.

    Based on Mirjalili et al. (2014) and provided algorithmic steps.
    """

    def __init__(self, obj_func, lb, ub, dim, n_wolves=12, max_iter=100):
        """Initialize GWO parameters.

        Parameters:
        - obj_func: Objective function to minimize
        - lb: Lower bound array or float
        - ub: Upper bound array or float
        - dim: Number of decision variables (dimension)
        - n_wolves: Population size (number of grey wolves)
        - max_iter: Maximum number of iterations
        """
        self.obj_func = obj_func
        self.dim = dim
        self.n_wolves = n_wolves
        self.max_iter = max_iter

        # Format lower and upper bounds as numpy arrays
        self.lb = np.array(lb) if isinstance(lb, list) else np.full(dim, lb)
        self.ub = np.array(ub) if isinstance(ub, list) else np.full(dim, ub)

    def optimize(self):
        # ------------------------------------------------------------------
        # Step 1 & 3: Population Initialization
        # Initialize positions of n wolves randomly within bounds
        # ------------------------------------------------------------------
        positions = np.random.uniform(
            low=self.lb, high=self.ub, size=(self.n_wolves, self.dim)
        )

        # Initialize Alpha, Beta, Delta positions and their fitness scores
        alpha_pos = np.zeros(self.dim)
        alpha_score = float("inf")

        beta_pos = np.zeros(self.dim)
        beta_score = float("inf")

        delta_pos = np.zeros(self.dim)
        delta_score = float("inf")

        # ------------------------------------------------------------------
        # Step 5 & 7: Evaluate initial population & Assign Alpha, Beta, Delta
        # ------------------------------------------------------------------
        for i in range(self.n_wolves):
            fitness = self.obj_func(positions[i])

            # Update Alpha, Beta, Delta based on fitness (minimization)
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        # Track history of best score over iterations
        convergence_curve = [alpha_score]

        # ------------------------------------------------------------------
        # Step 8: Main Optimization Loop
        # ------------------------------------------------------------------
        for t in range(self.max_iter):
            # Linearly decrease parameter 'a' from 2 to 0
            a = 2.0 - t * (2.0 / self.max_iter)

            # Update position of each search agent
            for i in range(self.n_wolves):
                for j in range(self.dim):
                    # --- Position update relative to Alpha ---
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1 = 2 * a * r1 - a  # Equation (3.3 / Eq 8)
                    C1 = 2 * r2  # Equation (3.4 / Eq 9)

                    D_alpha = abs(
                        C1 * alpha_pos[j] - positions[i, j]
                    )  # Equation (3.5)
                    X1 = alpha_pos[j] - A1 * D_alpha  # Equation (3.6)

                    # --- Position update relative to Beta ---
                    r1, r2 = np.random.rand(), np.random.rand()
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2

                    D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                    X2 = beta_pos[j] - A2 * D_beta

                    # --- Position update relative to Delta ---
                    r1, r2 = np.random.rand(), np.random.rand()
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2

                    D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                    X3 = delta_pos[j] - A3 * D_delta

                    # Average of Alpha, Beta, Delta positions (Equation 3.7 / Eq 12)
                    positions[i, j] = (X1 + X2 + X3) / 3.0

                # Clip positions within lower and upper search bounds
                positions[i] = np.clip(positions[i], self.lb, self.ub)

                # ----------------------------------------------------------
                # Step 13: Evaluate fitness of updated wolf
                # ----------------------------------------------------------
                fitness = self.obj_func(positions[i])

                # ----------------------------------------------------------
                # Step 15: Update Alpha, Beta, Delta wolves
                # ----------------------------------------------------------
                if fitness < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = fitness, positions[i].copy()
                elif fitness < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = fitness, positions[i].copy()
                elif fitness < delta_score:
                    delta_score, delta_pos = fitness, positions[i].copy()

            convergence_curve.append(alpha_score)

        # ------------------------------------------------------------------
        # Step 18: Produce and return the best solution found (Alpha)
        # ------------------------------------------------------------------
        return alpha_pos, alpha_score, convergence_curve


# =====================================================================
# Example Run: Minimizing the Korn function from slide 21
# f(x1, x2) = (x1 - 5)^2 + (x2 - 2)^2   ---> Global Minimum at (5, 2)
# =====================================================================
if __name__ == "__main__":

    def korn_function(x):
        return (x[0] - 5.0) ** 2 + (x[1] - 2.0) ** 2

    # Problem configuration
    dimensions = 2
    lower_bounds = [-10.0, -10.0]
    upper_bounds = [10.0, 10.0]
    num_wolves = 12
    iterations = 50

    # Instantiate and execute optimizer
    gwo = GreyWolfOptimizer(
        obj_func=korn_function,
        lb=lower_bounds,
        ub=upper_bounds,
        dim=dimensions,
        n_wolves=num_wolves,
        max_iter=iterations,
    )

    best_solution, best_fitness, curve = gwo.optimize()

    # Display results
    print("Optimization Complete!")
    print("-" * 40)
    print(f"Best Position Found (X_alpha) : {best_solution}")
    print(f"Best Fitness Value            : {best_fitness:.8f}")
    print(f"Theoretical Optimum           : [5.0, 2.0] with fitness 0.0")
     

import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# =====================================================================
# BENCHMARK FUNCTIONS (F1, F7, F9 from paper)
# =====================================================================


def f1_sphere(x):
    """F1: Sphere Function (Unimodal)"""
    return np.sum(x**2)


def f7_quartic(x):
    """F7: Quartic with Noise (Unimodal)"""
    return np.sum(
        np.arange(1, len(x) + 1) * (x**4)
    ) + np.random.uniform(0, 1)


def f9_rastrigin(x):
    """F9: Rastrigin Function (Multimodal)"""
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)


# Function configurations: (name, function, dimension, lower_bound, upper_bound)
functions_info = [
    ("F1", f1_sphere, 10, -100, 100),
    ("F7", f7_quartic, 10, -1.28, 1.28),
    ("F9", f9_rastrigin, 10, -5.12, 5.12),
]

# =====================================================================
# GREY WOLF OPTIMIZER WITH ANALYTICAL TRACKING
# =====================================================================


class GWO_Tracker:

    def __init__(self, obj_func, dim, lb, ub, n_wolves=6, max_iter=100):
        self.obj_func = obj_func
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.n_wolves = n_wolves
        self.max_iter = max_iter

    def optimize(self):
        # Initialize positions
        positions = np.random.uniform(
            self.lb, self.ub, (self.n_wolves, self.dim)
        )

        alpha_pos, alpha_score = np.zeros(self.dim), float("inf")
        beta_pos, beta_score = np.zeros(self.dim), float("inf")
        delta_pos, delta_score = np.zeros(self.dim), float("inf")

        # Tracking metrics for Figure 11 plots
        all_positions = []  # Search History
        trajectory = []  # 1st particle trajectory in 1st dim
        a_history = []  # Parameter 'a' decay
        fitness_history = []  # Best fitness of agents per iteration
        convergence_curve = []  # Best global fitness overall

        # Initial fitness evaluation
        for i in range(self.n_wolves):
            fitness = self.obj_func(positions[i])
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        # Optimization Loop
        for t in range(self.max_iter):
            a = 2.0 - t * (2.0 / self.max_iter)  # Parameter 'a' decreases 2 -> 0
            a_history.append(a)
            all_positions.append(positions.copy()[:, :2])  # Save 2D positions
            trajectory.append(positions[0, 0])  # Particle 0, Dimension 0

            iter_best_fitness = float("inf")

            for i in range(self.n_wolves):
                for j in range(self.dim):
                    # Alpha update
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1, C1 = 2 * a * r1 - a, 2 * r2
                    D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                    X1 = alpha_pos[j] - A1 * D_alpha

                    # Beta update
                    r1, r2 = np.random.rand(), np.random.rand()
                    A2, C2 = 2 * a * r1 - a, 2 * r2
                    D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                    X2 = beta_pos[j] - A2 * D_beta

                    # Delta update
                    r1, r2 = np.random.rand(), np.random.rand()
                    A3, C3 = 2 * a * r1 - a, 2 * r2
                    D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                    X3 = delta_pos[j] - A3 * D_delta

                    positions[i, j] = (X1 + X2 + X3) / 3.0

                # Bound handling
                positions[i] = np.clip(positions[i], self.lb, self.ub)

                # Fitness Evaluation
                fitness = self.obj_func(positions[i])
                if fitness < iter_best_fitness:
                    iter_best_fitness = fitness

                # Hierarchy Update
                if fitness < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = fitness, positions[i].copy()
                elif fitness < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = fitness, positions[i].copy()
                elif fitness < delta_score:
                    delta_score, delta_pos = fitness, positions[i].copy()

            fitness_history.append(iter_best_fitness)
            convergence_curve.append(alpha_score)

        return {
            "all_positions": np.array(all_positions),
            "trajectory": np.array(trajectory),
            "a_history": np.array(a_history),
            "fitness_history": np.array(fitness_history),
            "convergence_curve": np.array(convergence_curve),
        }


# =====================================================================
# FIGURE 11 MULTI-PANEL PLOTTING CODE
# =====================================================================

fig = plt.figure(figsize=(18, 9))
plt.subplots_adjust(wspace=0.35, hspace=0.4)

row_idx = 0

for func_name, func, dim, lb, ub in functions_info:
    # Run GWO tracker
    gwo = GWO_Tracker(
        obj_func=func, dim=dim, lb=lb, ub=ub, n_wolves=6, max_iter=100
    )
    res = gwo.optimize()

    # Grid mesh for 3D Surface & Contour
    x_range = np.linspace(lb, ub, 50)
    y_range = np.linspace(lb, ub, 50)
    X, Y = np.meshgrid(x_range, y_range)

    Z = np.zeros_like(X)
    for i in range(50):
        for j in range(50):
            # Evaluate 2D slices for visualization
            Z[i, j] = func(
                np.array(
                    [X[i, j], Y[i, j]] + [0] * (dim - 2)
                )  # Fill remaining dims with 0
            )

    # -----------------------------------------------------------------
    # Column 1: 3D Surface Topology Plot
    # -----------------------------------------------------------------
    ax1 = fig.add_subplot(3, 6, row_idx * 6 + 1, projection="3d")
    ax1.plot_surface(X, Y, Z, cmap="jet", edgecolor="none", alpha=0.85)
    ax1.set_title(func_name, fontweight="bold", fontsize=11)
    ax1.view_init(elev=45, azim=-45)

    # -----------------------------------------------------------------
    # Column 2: 2D Search History Plot
    # -----------------------------------------------------------------
    ax2 = fig.add_subplot(3, 6, row_idx * 6 + 2)
    ax2.contour(X, Y, Z, levels=12, cmap="gray", alpha=0.5)

    # Plot all positions of search agents
    flattened_positions = res["all_positions"].reshape(-1, 2)
    ax2.scatter(
        flattened_positions[:, 0],
        flattened_positions[:, 1],
        c="red",
        s=4,
        alpha=0.6,
        marker="o",
    )
    ax2.set_xlim([lb, ub])
    ax2.set_ylim([lb, ub])
    ax2.set_title("Search history", fontsize=10)

    # -----------------------------------------------------------------
    # Column 3: Parameter 'a' Decay Plot
    # -----------------------------------------------------------------
    ax3 = fig.add_subplot(3, 6, row_idx * 6 + 3)
    ax3.plot(res["a_history"], color="blue", linewidth=1.2)
    ax3.set_xlim([0, 100])
    ax3.set_ylim([0, 2])
    ax3.set_title("a", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6)

    # -----------------------------------------------------------------
    # Column 4: Trajectory in 1st Dimension
    # -----------------------------------------------------------------
    ax4 = fig.add_subplot(3, 6, row_idx * 6 + 4)
    ax4.plot(res["trajectory"], color="red", linewidth=1)
    ax4.set_xlim([0, 100])
    ax4.set_title("Trajectory in 1st dimension", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.6)

    # -----------------------------------------------------------------
    # Column 5: Fitness History (Semilog Plot)
    # -----------------------------------------------------------------
    ax5 = fig.add_subplot(3, 6, row_idx * 6 + 5)
    ax5.semilogy(res["fitness_history"], color="limegreen", linewidth=1)
    ax5.set_xlim([0, 100])
    ax5.set_title("Fitness history", fontsize=10)
    ax5.grid(True, linestyle=":", alpha=0.6)

    # -----------------------------------------------------------------
    # Column 6: Convergence Curve (Semilog Plot)
    # -----------------------------------------------------------------
    ax6 = fig.add_subplot(3, 6, row_idx * 6 + 6)
    ax6.semilogy(res["convergence_curve"], color="blue", linewidth=1.5)
    ax6.set_xlim([0, 100])
    ax6.set_title("Convergence curve", fontsize=10)
    ax6.grid(True, linestyle=":", alpha=0.6)

    row_idx += 1

plt.suptitle(
    "Figure 11: Search History, Trajectory, Fitness History, and Convergence Curves for F1, F7, and F9",
    fontsize=13,
    fontweight="bold",
    y=0.98,
)
plt.show()
     
