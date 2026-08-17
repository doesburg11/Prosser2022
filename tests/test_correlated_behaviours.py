import numpy as np

from prosser.correlated_behaviours import (
    evolve,
    initial_B,
    learn,
    make_trials,
    mutate,
    run_generation,
    u,
)
from prosser.landscapes import fitness, mc_constraints


def test_initial_B_is_identity():
    B = initial_B(6)
    assert np.array_equal(B, np.eye(6))


def test_u_is_matrix_vector_product():
    B = np.array([[1.0, 0.5], [0.5, 1.0]])
    p = np.array([2.0, -1.0])
    assert np.allclose(u(B, p), p @ B)


def test_mutate_respects_magnitude_bound():
    rng = np.random.default_rng(0)
    B = initial_B(10)
    for _ in range(200):
        Bp, k, l = mutate(B, rng, d=0.01)
        delta = Bp[k, l] - B[k, l]
        assert abs(delta) <= 0.01
        # only the (k, l) entry changed
        diff = Bp - B
        diff[k, l] = 0.0
        assert np.allclose(diff, 0.0)


def test_learn_without_learning_always_takes_last_trial():
    """Without learning, every trial's behavioural change is retained
    unconditionally (p.124) -- so the result must equal running the trial
    loop with no fitness check at all."""
    rng = np.random.default_rng(1)
    n = 6
    B = initial_B(n)
    B[0, 1] = B[1, 0] = 0.9  # force a strong, above-threshold connection
    epsilon = rng.uniform(-1, 1, size=n)
    C = mc_constraints(n_blocks=2, block_size=3)
    trials = make_trials(rng, n, eta=50, B=B)

    result = learn(B, epsilon, trials, with_learning=False, C=C)

    # reimplement the trial loop with no fitness gate, as a ground truth
    p = epsilon.copy()
    for c, r in trials:
        a = p.copy()
        row = B[c, :]
        mask = np.abs(row) >= r
        a[mask] = -np.sign(p[c] * row[mask]) * np.abs(p[mask])
        p = a
    expected = u(B, p)
    assert np.allclose(result, expected)


def test_learn_with_learning_never_produces_worse_fitness_than_epsilon():
    rng = np.random.default_rng(2)
    n = 12
    B = np.eye(n)
    B[0, 1] = B[1, 0] = 0.95
    C = mc_constraints(n_blocks=4, block_size=3)
    epsilon = rng.uniform(-1, 1, size=n)
    trials = make_trials(rng, n, eta=100, B=B)

    start_fitness = fitness(u(B, epsilon), C)
    result = learn(B, epsilon, trials, with_learning=True, C=C)
    assert fitness(result, C) >= start_fitness - 1e-9


def test_run_generation_elitism_never_decreases_fitness_for_same_epsilon():
    """SSWM + eq. 6.1's elitist acceptance rule: for a fixed environment,
    a generation's sequence of mutation tests can only match or improve the
    learnt phenotype's fitness relative to the starting B."""
    rng = np.random.default_rng(3)
    n = 12
    B = initial_B(n)
    C = mc_constraints(n_blocks=4, block_size=3)
    epsilon = rng.uniform(-1, 1, size=n)

    trials = make_trials(rng, n, eta=50, B=B)
    start_fit = fitness(learn(B, epsilon, trials, with_learning=True, C=C), C)

    _, final_fit = run_generation(
        B, rng, epsilon, C, eta=50, d=3e-3, with_learning=True, trials=trials,
    )
    assert final_fit >= start_fit - 1e-9


def test_evolve_runs_and_returns_bounded_correlations():
    C = mc_constraints(n_blocks=4, block_size=3, p=0.01)
    result = evolve(n_blocks=4, block_size=3, generations=50, C=C, eta=50, d=3e-3, seed=42, log_every=10)
    assert len(result.generations) == 5
    assert len(result.thresholded_fitness) == 5
    assert np.all(np.abs(result.B) <= 1.0 + 1e-9)


def test_connection_density_restricts_mutable_entries():
    C = mc_constraints(n_blocks=4, block_size=3, p=0.01)
    result = evolve(
        n_blocks=4, block_size=3, generations=30, C=C, eta=30, d=3e-3,
        seed=7, log_every=10, connection_density=0.1,
    )
    # with a low connection density, most off-diagonal entries should be
    # untouched (still their initial-B value of 0)
    off_diag = result.B.copy()
    np.fill_diagonal(off_diag, 0.0)
    n = result.B.shape[0]
    fraction_zero = np.count_nonzero(off_diag == 0.0) / (n * n - n)
    assert fraction_zero > 0.5
