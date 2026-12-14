"""
MDO with NSGA-II, following Eq. (12) of Yao, Moon & Bi (2017).
Product: one customised 3D-printed drone arm.

Design variables  X = [Mr, Pr, D]            (3 variables)
    x1 = Mr : material index   (0 ABS, 1 PA12, 2 CF-Nylon, 3 AlSi10Mg)
    x2 = Pr : AM process gene  (decoded to FDM / SLS / SLM)
    x3 = D  : arm length (mm)

Objectives (3)                               (Eq. 3, 6, 7)
    max  U_F   functionality utility  = beta . A(X)     (Eq. 2, part-worth)
    max  U_P   personal performance   = -|| (T - P(X)) / T ||
    min  TC    total cost = C_fab + dC_design_cust(D) + dC_process_setup(Pr)

Constraints                                  (Eq. 9, 10, 11)
    h1 : deflection  MM(X) <= delta_critical      (ANN metamodel of the structure)
    h2 : D_min(Pr) <= D <= D_max(Pr)              (AM dimensional limits)
    g1 : Pr in Pr(Mr)                             (process must suit the material)

Disciplines and coupling (paper Fig. 1)
    D3 structural mechanics -> deflection, mass
    D1 customer preference  <- deflection (stiffness attribute), mass, length
    D2 AM costing           <- mass (material, print time), length, process
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans

OUT = ""
np.random.seed(42)

# ------------------------------------------------------------------ data tables
MATERIALS = ["ABS", "PA12", "CF-Nylon", "AlSi10Mg"]
PROCESSES = ["FDM", "SLS", "SLM"]
E_GPA   = np.array([2.1, 1.7, 7.0, 70.0])
RHO     = np.array([1040, 1010, 1200, 2670.0])      # kg/m3
C_MAT   = np.array([30, 60, 150, 120.0])            # $/kg
ALLOWED = np.array([[0, 0], [1, 1], [0, 1], [2, 2]])  # Pr(Mr), Table-4 style
RATE    = np.array([30.0, 60.0, 25.0])              # print rate g/h
C_OP    = np.array([5.0, 25.0, 60.0])               # machine $/h
C_MAN   = 8.0                                       # manpower $/h
C_SETUP = np.array([20.0, 80.0, 200.0])             # dC_process_setup(Pr)
D_MIN   = np.array([100.0, 100.0, 100.0])           # D_min(Pr)  mm
D_MAX   = np.array([300.0, 250.0, 200.0])           # D_max(Pr)  mm

DELTA_CRIT = 6.0                                    # mm  (h1)
BETA = np.array([0.6, 0.4])                         # part-worth weights [stiffness, lightness]
T_TARGET = np.array([220.0, 0.040])                 # customer target: length mm, arm mass kg
G = 9.81
I_ARM = np.pi / 64 * (16**4 - 12**4) * 1e-12        # m^4 (16 mm tube, 2 mm wall)
A_ARM = np.pi / 4 * (16**2 - 12**2) * 1e-6          # m^2
M_BODY = 1.0                                        # kg (rest of drone)

# ------------------------------------------------------------------ GA settings
population_size = 100
max_generations = 200
number_of_variables = 3
number_of_objectives = 3
lower_bound = np.array([0.0, 0.0, 100.0])
upper_bound = np.array([3.999, 3.999, 300.0])
discrete = np.array([True, True, False])
crossover_probability = 0.9
mutation_probability = 0.2
mutation_strength = 0.1


# ================================================================== DISCIPLINE 3
# "FEM": cantilever tip deflection, replaced by an ANN metamodel (paper Fig. 2)
def fem_deflection(L_mm, E_gpa, F):
    return F * (L_mm / 1000) ** 3 / (3 * E_gpa * 1e9 * I_ARM) * 1000     # mm


def build_metamodel(n=4000):
    rng = np.random.default_rng(0)
    L = rng.uniform(100, 300, n); E = rng.uniform(1, 80, n); F = rng.uniform(1, 12, n)   # sample points Xs
    Ys = fem_deflection(L, E, F)                                                          # FEM outputs Ys
    X = np.column_stack((L, E, F))
    idx = rng.permutation(n); tr, te = idx[:3200], idx[3200:]
    mm = make_pipeline(StandardScaler(),
                       MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=1500, random_state=0))
    mm.fit(X[tr], np.log(Ys[tr]))                                                         # ANN training
    r2 = r2_score(Ys[te], np.exp(mm.predict(X[te])))
    return mm, r2


metamodel, r2 = build_metamodel()
print(f"ANN metamodel of the structure: R2 = {r2:.4f}")


# ================================================================== DECODE (+ g1 repair)
def decode(x):
    mat = np.clip(np.floor(x[:, 0]).astype(int), 0, 3)
    pick = np.clip(np.floor(x[:, 1] / 4 * 2).astype(int), 0, 1)
    proc = ALLOWED[mat, pick]                     # g1: Pr is always drawn from Pr(Mr)
    return mat, proc, x[:, 2]


# ================================================================== OBJECTIVES + CONSTRAINTS
def objective_function(x):
    mat, proc, L = decode(x)

    # ---- structural mechanics (Discipline 3)
    m_arm = A_ARM * (L / 1000) * RHO[mat]
    m_total = M_BODY + 4 * m_arm
    force = 2.0 * m_total * G / 4                  # 2 g manoeuvre load per arm
    delta = np.exp(metamodel.predict(np.column_stack((L, E_GPA[mat], force))))   # MM(X)

    # ---- customer preference modelling (Discipline 1)   [uses output of D3]
    stiffness = np.clip(1 - delta / DELTA_CRIT, 0, 1)         # attribute A1(X)
    lightness = np.clip(1 - m_arm / 0.10, 0, 1)               # attribute A2(X)
    UF = BETA[0] * stiffness + BETA[1] * lightness            # Eq. (2)/(3)
    P = np.column_stack((L, m_arm))
    match = np.linalg.norm((T_TARGET - P) / T_TARGET, axis=1)  # Eq. (5)
    UP = -match                                               # Eq. (6)  (<= 0)

    # ---- AM production costing (Discipline 2)           [uses mass from D3 chain]
    t_print = m_arm * 1000 / RATE[proc]                       # h
    c_fab = C_MAT[mat] * m_arm + (C_OP[proc] + C_MAN) * t_print          # Eq. (8)
    d_custom = 0.1 * np.abs(L - 200.0)                                    # dC_DesignCust(D)
    TC = 4 * (c_fab + d_custom) + C_SETUP[proc]                           # Eq. (7)

    # ---- constraint violations (normalised)
    h1 = np.maximum(0, delta - DELTA_CRIT) / DELTA_CRIT
    h2 = (np.maximum(0, L - D_MAX[proc]) + np.maximum(0, D_MIN[proc] - L)) / 100
    violation = h1 + h2

    F = np.column_stack((-UF, -UP, TC))           # NSGA-II minimises: negate the maximised ones
    return F, violation


def penalised(F, v):
    F = F.copy(); bad = v > 0
    F[bad] += 1e4 + 1e4 * v[bad, None]
    return F


# ================================================================== NSGA-II (your structure)
def initialize_population():
    return np.random.uniform(lower_bound, upper_bound, (population_size, number_of_variables))


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def non_dominated_sort(objectives):
    le = (objectives[:, None, :] <= objectives[None, :, :]).all(2)
    lt = (objectives[:, None, :] < objectives[None, :, :]).any(2)
    dom = le & lt
    count = dom.sum(0)
    fronts, current = [], list(np.where(count == 0)[0])
    while current:
        fronts.append(current)
        nxt = []
        for p in current:
            for q in np.where(dom[p])[0]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        current = nxt
    return fronts


def calculate_crowding_distance(objectives, front):
    distance = np.zeros(len(front))
    if len(front) <= 2:
        distance[:] = np.inf
        return distance
    fo = objectives[front]
    for m in range(objectives.shape[1]):
        order = np.argsort(fo[:, m])
        distance[order[0]] = distance[order[-1]] = np.inf
        rng_ = fo[order[-1], m] - fo[order[0], m]
        if rng_ == 0:
            continue
        for i in range(1, len(front) - 1):
            distance[order[i]] += (fo[order[i + 1], m] - fo[order[i - 1], m]) / rng_
    return distance


def assign_rank_and_crowding(objectives):
    fronts = non_dominated_sort(objectives)
    rank = np.zeros(len(objectives), dtype=int)
    crowding = np.zeros(len(objectives))
    for i, front in enumerate(fronts):
        rank[front] = i
        crowding[front] = calculate_crowding_distance(objectives, front)
    return rank, crowding, fronts


def tournament_selection(population, rank, crowding):
    i, j = np.random.randint(0, len(population), 2)
    if rank[i] < rank[j]:
        return population[i].copy()
    elif rank[j] < rank[i]:
        return population[j].copy()
    return population[i].copy() if crowding[i] > crowding[j] else population[j].copy()


def crossover(parent1, parent2):                  # your blend crossover
    child1, child2 = parent1.copy(), parent2.copy()
    if np.random.rand() < crossover_probability:
        alpha = np.random.rand(number_of_variables)
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = alpha * parent2 + (1 - alpha) * parent1
    return np.clip(child1, lower_bound, upper_bound), np.clip(child2, lower_bound, upper_bound)


def mutate(individual):                           # scaled per variable; discrete genes are re-drawn
    for i in range(number_of_variables):
        if np.random.rand() < mutation_probability:
            if discrete[i]:
                individual[i] = np.random.uniform(lower_bound[i], upper_bound[i])
            else:
                individual[i] += np.random.normal(0, mutation_strength * (upper_bound[i] - lower_bound[i]))
    return np.clip(individual, lower_bound, upper_bound)


# ================================================================== MAIN LOOP
population = initialize_population()
raw, viol = objective_function(population)
objectives = penalised(raw, viol)

for generation in range(max_generations):
    rank, crowding, _ = assign_rank_and_crowding(objectives)

    offspring = []
    while len(offspring) < population_size:
        c1, c2 = crossover(tournament_selection(population, rank, crowding),
                           tournament_selection(population, rank, crowding))
        offspring += [mutate(c1), mutate(c2)]
    offspring = np.array(offspring[:population_size])
    off_raw, off_viol = objective_function(offspring)

    comb_pop = np.vstack((population, offspring))
    comb_raw = np.vstack((raw, off_raw))
    comb_viol = np.concatenate((viol, off_viol))
    comb_obj = penalised(comb_raw, comb_viol)

    chosen = []
    for front in non_dominated_sort(comb_obj):
        if len(chosen) + len(front) <= population_size:
            chosen += list(front)
        else:
            cd = calculate_crowding_distance(comb_obj, front)
            order = np.argsort(-cd)
            chosen += [front[k] for k in order[:population_size - len(chosen)]]
            break

    population, raw, viol, objectives = comb_pop[chosen], comb_raw[chosen], comb_viol[chosen], comb_obj[chosen]
    if generation % 40 == 0:
        print(f"Generation {generation:3d} | feasible {np.sum(viol == 0):3d}/{population_size}")

# ================================================================== RESULTS
feas = np.where(viol == 0)[0]
first = [feas[i] for i in non_dominated_sort(raw[feas])[0]]
P, PF = population[first], raw[first]
mat, proc, L = decode(P)

UF, UP, TC = -PF[:, 0], -PF[:, 1], PF[:, 2]
print(f"\nPareto-optimal feasible solutions: {len(P)}")
print(f"  functionality utility U_F : {UF.min():.3f} .. {UF.max():.3f}")
print(f"  performance utility  U_P : {UP.min():.3f} .. {UP.max():.3f}")
print(f"  total cost TC ($)        : {TC.min():.1f} .. {TC.max():.1f}")

# clusters = distinct (material, process) choices, as in the paper's Table 6
print("\nClusters (same material + process, different length):")
keys = sorted(set(zip(mat, proc)))
for k_, (mi, pi) in enumerate(keys, 1):
    m = (mat == mi) & (proc == pi)
    print(f"  Cluster {k_}: {MATERIALS[mi]:8s} via {PROCESSES[pi]} | n={m.sum():3d} | "
          f"L={L[m].min():.0f}-{L[m].max():.0f} mm | U_F={UF[m].mean():.2f} | "
          f"U_P={UP[m].mean():.2f} | cost=${TC[m].mean():.0f}")

# constraint check on the final set
_, v_chk = objective_function(P)
print(f"\nConstraint check: max violation over Pareto set = {v_chk.max():.2e}  (0 = all h1, h2, g1 satisfied)")

# ================================================================== PLOTS
from pathlib import Path
plot_dir = Path(OUT) / "pareto_results"
plot_dir.mkdir(parents=True, exist_ok=True)
colors = {key: plt.cm.tab10(k % 10) for k, key in enumerate(keys)}

# Combined plot, with consistent colors and labels
fig = plt.figure(figsize=(16, 5.5))
ax = fig.add_subplot(131, projection="3d")
ax2 = fig.add_subplot(132)
ax3 = fig.add_subplot(133)
for mi, pi in keys:
    m = (mat == mi) & (proc == pi)
    name = f"{MATERIALS[mi]}/{PROCESSES[pi]}"
    c = colors[(mi, pi)]
    ax.scatter(UF[m], UP[m], TC[m], color=c, s=25, label=name)
    ax2.scatter(TC[m], UF[m], color=c, s=25, label=name)
    ax3.scatter(TC[m], UP[m], color=c, s=25, label=name)
ax.set(xlabel="Functionality utility", ylabel="Personal performance utility", zlabel="Total cost ($)", title="3D Pareto front")
ax2.set(xlabel="Total cost ($)", ylabel="Functionality utility", title="Cost vs functionality")
ax3.set(xlabel="Total cost ($)", ylabel="Personal performance utility", title="Cost vs performance match")
for a in (ax, ax2, ax3):
    a.legend(fontsize=7)
    a.grid(True)
fig.tight_layout()
fig.savefig(plot_dir / "pareto_3objective.png", dpi=300)
plt.show()
plt.close(fig)

# Separate each material-process subset of the global Pareto front
for mi, pi in keys:
    m = (mat == mi) & (proc == pi)
    name = f"{MATERIALS[mi]}/{PROCESSES[pi]}"
    stem = f"{MATERIALS[mi]}_{PROCESSES[pi]}"
    c = colors[(mi, pi)]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(UF[m], UP[m], TC[m], color=c, s=35)
    ax.set(xlabel="Functionality utility (max)", ylabel="Personal performance utility (max)", zlabel="Total cost ($)", title=f"3D Pareto front - {name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{stem}_3D.png", dpi=300)
    plt.show()
    plt.close(fig)
    for values, label, suffix in [(UF, "Functionality utility", "Cost_Functionality"), (UP, "Personal performance utility", "Cost_Performance")]:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(TC[m], values[m], color=c, s=35)
        ax.set(xlabel="Total cost ($)", ylabel=label, title=f"Cost vs {label.lower()} - {name}")
        ax.grid(True, alpha=0.4)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{stem}_{suffix}.png", dpi=300)
        plt.show()
        plt.close(fig)
print(f"Saved {1 + 3 * len(keys)} plot files in {plot_dir.resolve()}")
