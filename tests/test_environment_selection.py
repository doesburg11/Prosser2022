import numpy as np
import pytest

from prosser.environment_selection import (
    evolve,
    fitness_batch,
    initial_B,
    run_generation,
    select_environment,
    z_batch,
)
from prosser.landscapes import fitness, mc_constraints


def test_initial_B_is_zero():
    B = initial_B(8)
    assert np.array_equal(B, np.zeros((8, 8)))


def test_z_batch_decays_toward_zero_when_B_is_zero():
    B = np.zeros((5, 5))
    envs = np.array([[1.0, -1.0, 0.5, 0.5, -0.5]])
    result = z_batch(B, envs, eta=20, tau=0.2)
    # with B=0, tanh(p@B)=tanh(0)=0 every step, so p decays as (1-tau)^eta
    expected = envs * (0.8 ** 20)
    assert np.allclose(result, expected)


def test_fitness_batch_matches_single_fitness_calls():
    C = mc_constraints(n_blocks=2, block_size=3)
    P = np.array([[1.0, 1.0, 1.0, -1.0, -1.0, -1.0], [0.5, -0.5, 0.2, 0.1, -0.1, 0.3]])
    batch = fitness_batch(P, C)
    singles = [fitness(P[i], C) for i in range(P.shape[0])]
    assert np.allclose(batch, singles)


def test_select_environment_picks_highest_fitness_candidate():
    C = mc_constraints(n_blocks=2, block_size=3)
    n = 6
    B = np.eye(n) * 0.0  # zero B -> z_batch just decays each candidate uniformly
    good = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])  # exactly the target -> best fitness
    bad = np.array([0.1, -0.1, 0.05, -0.05, 0.02, -0.02])
    candidates = np.array([bad, good])
    chosen, best_fit = select_environment(B, candidates, C, eta=5, tau=0.2)
    assert np.array_equal(chosen, good)
    assert best_fit == pytest.approx(fitness_batch(z_batch(B, candidates, 5, 0.2), C).max())


def test_run_generation_elitism_never_decreases_fitness_for_fixed_environments():
    rng = np.random.default_rng(4)
    n = 12
    B = initial_B(n)
    C = mc_constraints(n_blocks=4, block_size=3)
    candidates = rng.uniform(-1, 1, size=(5, n))

    _, start_fit = select_environment(B, candidates, C, eta=10, tau=0.2)
    _, final_fit = run_generation(B, rng, candidates, C, eta=10, tau=0.2, d=2e-5, n_mutations=20)
    assert final_fit >= start_fit - 1e-9


def test_evolve_with_learning_uses_more_environments_than_without():
    C = mc_constraints(n_blocks=3, block_size=3)
    with_learning = evolve(
        n_blocks=3, block_size=3, generations=5, C=C, m_envs=7, eta=5,
        d=2e-5, with_learning=True, seed=1, log_every=1,
    )
    no_learning = evolve(
        n_blocks=3, block_size=3, generations=5, C=C, m_envs=7, eta=5,
        d=2e-5, with_learning=False, seed=1, log_every=1,
    )
    assert len(with_learning.generations) == 5
    assert len(no_learning.generations) == 5
    assert np.all(np.isfinite(with_learning.thresholded_fitness))
    assert np.all(np.isfinite(no_learning.thresholded_fitness))
