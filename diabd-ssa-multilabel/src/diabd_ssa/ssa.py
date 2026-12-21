"""Salp Swarm Algorithm (Mirjalili et al., 2017) for joint feature selection and hyperparameter search.

A position holds d feature coordinates in [0, 1] (feature j selected when > 0.5) followed by the
classifier hyperparameters within their search bounds.
"""
import numpy as np

from . import config as C


def decode_mask(position, n_features, threshold=C.FEATURE_THRESHOLD):
    mask = np.asarray(position[:n_features]) > threshold
    if not mask.any():                          # never return an empty subset
        mask[int(np.argmax(position[:n_features]))] = True
    return mask


def salp_swarm(fitness, lower, upper, n_pop=C.SSA_POPULATION, n_iter=C.SSA_ITERATIONS, seed=0):
    """Maximise `fitness(position)` over the box [lower, upper].

    Iteration 0 evaluates a random initial population; each of the remaining n_iter - 1 iterations
    updates and evaluates every salp, so the total budget is n_pop * n_iter evaluations.
    Leaders (first half of the chain) move around the food source F:
        x = F +/- c1 * ((ub - lb) * c2 + lb),  c1 = 2 exp(-(4 t / L)^2)
    followers move to the midpoint of themselves and the preceding salp.

    Returns (best_position, best_fitness, history) where history lists (evaluation, fitness, best_so_far).
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lower, float), np.asarray(upper, float)
    pop = lb + rng.random((n_pop, len(lb))) * (ub - lb)
    history = []
    vals = []
    for p in pop:
        vals.append(fitness(p))
        history.append(vals[-1])
    vals = np.asarray(vals)
    best, best_f = pop[int(np.argmax(vals))].copy(), float(vals.max())
    for t in range(1, n_iter):
        c1 = 2 * np.exp(-(4 * t / n_iter) ** 2)
        for i in range(n_pop):
            if i < n_pop // 2:
                c2, c3 = rng.random(len(lb)), rng.random(len(lb))
                step = c1 * ((ub - lb) * c2 + lb)
                pop[i] = np.where(c3 >= 0.5, best + step, best - step)
            else:
                pop[i] = 0.5 * (pop[i] + pop[i - 1])
            pop[i] = np.clip(pop[i], lb, ub)
            f = fitness(pop[i])
            history.append(f)
            if f > best_f:
                best_f, best = float(f), pop[i].copy()
    running = np.maximum.accumulate(history)
    return best, best_f, [(k + 1, float(h), float(r)) for k, (h, r) in enumerate(zip(history, running))]


def random_search(fitness, lower, upper, n_eval=C.SSA_POPULATION * C.SSA_ITERATIONS, n_first=C.SSA_POPULATION, seed=0):
    """Matched random-search baseline: n_eval candidates drawn uniformly from [lower, upper].

    The first n_first candidates are drawn exactly as the initial SSA population with the same seed, so the two
    methods share their first candidates and any later difference reflects the search strategy alone.
    Returns (best_position, best_fitness, history) in the same format as salp_swarm.
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lower, float), np.asarray(upper, float)
    first = lb + rng.random((min(n_first, n_eval), len(lb))) * (ub - lb)
    cands = list(first) + [lb + rng.random(len(lb)) * (ub - lb) for _ in range(n_eval - len(first))]
    history, best, best_f = [], None, -np.inf
    for c in cands:
        f = fitness(c)
        history.append(f)
        if f > best_f:
            best_f, best = float(f), np.array(c, copy=True)
    running = np.maximum.accumulate(history)
    return best, best_f, [(k + 1, float(h), float(r)) for k, (h, r) in enumerate(zip(history, running))]
