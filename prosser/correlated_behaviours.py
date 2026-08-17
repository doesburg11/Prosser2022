"""Correlated Behaviours (CB) model -- Prosser (2022), Chapter 6.

Learning directly alters the expression of innate behaviours by trialling
combinations of behaviours together, biased by their genetic correlation
strength (matrix B). Evolution mutates B; selection compares the fitness of
the *learnt* phenotype with and without a mutation. There is no cost of
learning and no stable learnt target -- the point of this model is to show
that genetic assimilation and a Baldwin Optimizing Effect can still occur
under those relaxed conditions (eq. 6.1-6.6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landscapes import fitness, thresholded_fitness


def initial_B(n: int) -> np.ndarray:
    """B starts as the identity matrix (p.124): no correlations beyond
    self-connection, unlike the ESDP/Environment Selection models which
    start at zero."""
    return np.eye(n)


def u(B: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Innate behavioural expression function (eq. 6.6): u(B, p) = pB."""
    return p @ B


def make_trials(rng: np.random.Generator, n: int, eta: int, B: np.ndarray):
    """Predetermine the eta learning trials' random focal behaviour and
    threshold for one generation (eq. 6.2-6.3), so B and every mutation
    B' tested that generation are compared using identical randomness
    (required for the SSWM comparison to be meaningful, p.119-120,123)."""
    alpha = float(np.mean(np.abs(B)))
    thresholds = rng.uniform(alpha, 1.0, size=eta)
    focal = rng.integers(0, n, size=eta)
    return list(zip(focal.tolist(), thresholds.tolist()))


def learn(B: np.ndarray, epsilon: np.ndarray, trials, with_learning: bool, C: np.ndarray) -> np.ndarray:
    """v function (eq. 6.2, 6.4, 6.5): trial-and-error learning across eta
    trials, returning the final learnt phenotype's behavioural expression
    u(B, p_eta). With learning, a trial's behaviour change is only kept if
    it is fitter (eq. 6.4); without learning, every trial's change is kept
    unconditionally (p.124)."""
    p = epsilon.copy()
    for c, r in trials:
        a = p.copy()
        row = B[c, :]
        mask = np.abs(row) >= r
        a[mask] = -np.sign(p[c] * row[mask]) * np.abs(p[mask])
        if with_learning:
            if fitness(u(B, a), C) >= fitness(u(B, p), C):
                p = a
        else:
            p = a
    return u(B, p)


def mutate(B: np.ndarray, rng: np.random.Generator, d: float):
    n = B.shape[0]
    k, l = rng.integers(0, n, size=2)
    gamma = float(rng.uniform(-d, d))
    Bp = B.copy()
    Bp[k, l] += gamma
    return Bp, k, l


def run_generation(
    B: np.ndarray,
    rng: np.random.Generator,
    epsilon: np.ndarray,
    C: np.ndarray,
    eta: int,
    d: float,
    with_learning: bool,
    connection_mask: np.ndarray | None = None,
    trials=None,
) -> tuple[np.ndarray, float]:
    """One generation: n mutations to B (p.122 -- n, not n^2, unlike the
    ESDP/Environment Selection models), each accepted only if it does not
    reduce the fitness of the learnt phenotype (eq. 6.1). `trials` can be
    injected (e.g. for testing); otherwise it is freshly predetermined
    from B and rng, per generation, as the model specifies."""
    n = B.shape[0]
    if trials is None:
        trials = make_trials(rng, n, eta, B)
    current_fit = fitness(learn(B, epsilon, trials, with_learning, C), C)
    for _ in range(n):
        Bp, k, l = mutate(B, rng, d)
        if abs(Bp[k, l]) > 1.0:
            continue
        if connection_mask is not None and not connection_mask[k, l]:
            continue
        trial_fit = fitness(learn(Bp, epsilon, trials, with_learning, C), C)
        if trial_fit >= current_fit:
            B = Bp
            current_fit = trial_fit
    return B, current_fit


@dataclass
class CBResult:
    generations: list
    thresholded_fitness: list
    B: np.ndarray


def evolve(
    n_blocks: int,
    block_size: int,
    generations: int,
    C: np.ndarray,
    eta: int = 300,
    d: float = 3e-3,
    with_learning: bool = True,
    seed: int = 0,
    log_every: int = 200,
    connection_density: float | None = None,
) -> CBResult:
    """Run the Correlated Behaviours model for `generations` generations on
    a given landscape (constraints matrix C), logging thresholded fitness
    every `log_every` generations (Figure 6.4/6.9 style)."""
    rng = np.random.default_rng(seed)
    n = n_blocks * block_size
    B = initial_B(n)

    connection_mask = None
    if connection_density is not None:
        F = rng.uniform(0.0, 1.0, size=(n, n))
        connection_mask = F <= connection_density

    gens, fits = [], []
    for gen in range(1, generations + 1):
        epsilon = rng.uniform(-1.0, 1.0, size=n)
        B, _ = run_generation(B, rng, epsilon, C, eta, d, with_learning, connection_mask)
        if gen % log_every == 0:
            trials = make_trials(rng, n, eta, B)
            p_learnt = learn(B, epsilon, trials, with_learning, C)
            gens.append(gen)
            fits.append(thresholded_fitness(p_learnt, C))
    return CBResult(gens, fits, B)
