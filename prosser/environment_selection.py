"""Environment Selection (ES) model -- Prosser (2022), Chapter 7.

Learning does not touch behavioural traits directly. Instead, the
individual trial-and-error tests m candidate environments and resides in
whichever one gives its (purely genetically determined) innate behaviour
the best fitness -- an indirect causal route from learning to selection
(eq. 7.1-7.5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landscapes import fitness, thresholded_fitness


def initial_B(n: int) -> np.ndarray:
    """B starts at zero (p.144): complete absence of correlations, same
    convention as the ESDP model, unlike the Correlated Behaviours model."""
    return np.zeros((n, n))


def z_batch(B: np.ndarray, envs: np.ndarray, eta: int, tau: float) -> np.ndarray:
    """Innate behavioural expression function (eq. 7.4), vectorised over a
    batch of candidate environments: envs is (m, n), returns (m, n) of
    developed phenotypes after eta steps."""
    p = envs.copy()
    for _ in range(eta):
        p = (1.0 - tau) * p + np.tanh(p @ B)
    return p


def fitness_batch(P: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.einsum("mi,ij,mj->m", P, C, P)


def select_environment(B: np.ndarray, candidate_envs: np.ndarray, C: np.ndarray, eta: int, tau: float):
    """v function (eq. 7.2-7.3): pick whichever candidate environment
    produces the fittest innate behavioural expression."""
    P = z_batch(B, candidate_envs, eta, tau)
    fits = fitness_batch(P, C)
    q = int(np.argmax(fits))
    return candidate_envs[q], float(fits[q])


def mutate(B: np.ndarray, rng: np.random.Generator, d: float):
    n = B.shape[0]
    k, l = rng.integers(0, n, size=2)
    gamma = float(rng.uniform(-d, d))
    Bp = B.copy()
    Bp[k, l] += gamma
    return Bp


def run_generation(
    B: np.ndarray,
    rng: np.random.Generator,
    candidate_envs: np.ndarray,
    C: np.ndarray,
    eta: int,
    tau: float,
    d: float,
    n_mutations: int,
) -> tuple[np.ndarray, float]:
    """One generation: n^2 mutations to B (p.144), each accepted only if
    it does not reduce the fitness of the best-environment innate
    behaviour (eq. 7.1)."""
    n = B.shape[0]
    _, current_fit = select_environment(B, candidate_envs, C, eta, tau)
    for _ in range(n_mutations):
        Bp = mutate(B, rng, d)
        _, trial_fit = select_environment(Bp, candidate_envs, C, eta, tau)
        if trial_fit >= current_fit:
            B = Bp
            current_fit = trial_fit
    return B, current_fit


@dataclass
class ESResult:
    generations: list
    thresholded_fitness: list
    B: np.ndarray


def evolve(
    n_blocks: int,
    block_size: int,
    generations: int,
    C: np.ndarray,
    m_envs: int = 20,
    eta: int = 20,
    tau: float = 0.2,
    d: float = 2e-5,
    with_learning: bool = True,
    seed: int = 0,
    log_every: int = 100,
) -> ESResult:
    """Run the Environment Selection model for `generations` generations on
    a given landscape, logging thresholded fitness every `log_every`
    generations (Figure 7.3/7.4 style). Without learning, only one
    candidate environment is tested per generation (m=1, p.145)."""
    rng = np.random.default_rng(seed)
    n = n_blocks * block_size
    B = initial_B(n)
    m = m_envs if with_learning else 1
    n_mutations = n * n

    gens, fits = [], []
    for gen in range(1, generations + 1):
        candidate_envs = rng.uniform(-1.0, 1.0, size=(m, n))
        B, _ = run_generation(B, rng, candidate_envs, C, eta, tau, d, n_mutations)
        if gen % log_every == 0:
            chosen, _ = select_environment(B, candidate_envs, C, eta, tau)
            p_final = z_batch(B, chosen[None, :], eta, tau)[0]
            gens.append(gen)
            fits.append(thresholded_fitness(p_final, C))
    return ESResult(gens, fits, B)
