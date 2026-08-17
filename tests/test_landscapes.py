import numpy as np
import pytest

from prosser.landscapes import (
    cs_constraints,
    cs_target,
    cs_target_image,
    fitness,
    mc_constraints,
    mc_target,
    threshold,
    thresholded_fitness,
)


def test_mc_target_alternates_cleanly_by_block():
    t = mc_target(n_blocks=4, block_size=3)
    assert t.tolist() == [-1, -1, -1, 1, 1, 1, -1, -1, -1, 1, 1, 1]


def test_mc_target_values_are_plus_minus_one():
    t = mc_target(n_blocks=10, block_size=10)
    assert set(np.unique(t).tolist()) <= {1.0, -1.0}
    assert t.shape == (100,)


def test_mc_constraints_diagonal_and_within_block():
    C = mc_constraints(n_blocks=2, block_size=3, p=0.01)
    assert np.allclose(np.diag(C), 1.0)
    # indices 0,1,2 are one block -- all strongly (1.0) connected
    assert np.allclose(C[0, 1], 1.0)
    assert np.allclose(C[0, 2], 1.0)
    assert np.allclose(C[3, 4], 1.0)


def test_mc_constraints_between_block_sign():
    C = mc_constraints(n_blocks=2, block_size=3, p=0.01)
    t = mc_target(n_blocks=2, block_size=3)
    # index 0 (block0, t=-1) vs index 5 (block1, t=1): opposite sign, far apart -> -p
    assert C[0, 5] == pytest.approx(-0.01)


def test_mc_constraints_symmetric():
    C = mc_constraints(n_blocks=5, block_size=4, p=0.02)
    assert np.allclose(C, C.T)


def test_mc_global_optimum_is_target_itself():
    C = mc_constraints(n_blocks=10, block_size=10, p=0.01)
    t = mc_target(n_blocks=10, block_size=10)
    opt = fitness(t, C)
    # the target's own thresholded fitness should equal the raw optimum,
    # and its complement -t must score identically (quadratic form)
    assert fitness(-t, C) == pytest.approx(opt)
    assert thresholded_fitness(t, C) == pytest.approx(opt)


def test_cs_target_image_outer_ring_is_positive():
    M = cs_target_image(10)
    assert np.all(M[0, :] == 1.0)
    assert np.all(M[:, 0] == 1.0)
    assert np.all(M[-1, :] == 1.0)


def test_cs_target_image_alternates_by_ring():
    M = cs_target_image(10)
    # ring 1 (one cell in from the edge) should be -1
    assert M[1, 1] == -1.0


def test_cs_target_matches_flattened_image():
    M = cs_target_image(6)
    t = cs_target(6)
    assert t.tolist() == M.flatten().tolist()


def test_cs_constraints_diagonal_is_one():
    C = cs_constraints(6)
    assert np.allclose(np.diag(C), 1.0)


def test_cs_constraints_only_local_neighbours_nonzero_offdiag():
    side = 5
    C = cs_constraints(side)
    n = side * side
    off_diag = C.copy()
    np.fill_diagonal(off_diag, 0.0)
    nonzero_per_row = np.count_nonzero(off_diag, axis=1)
    # interior cells have exactly 4 neighbours, edge/corner cells fewer
    assert nonzero_per_row.max() <= 4
    assert nonzero_per_row.min() >= 2


def test_cs_constraints_symmetric():
    C = cs_constraints(7)
    assert np.allclose(C, C.T)


def test_threshold_ties_go_positive():
    p = np.array([0.5, -0.1, 0.0, -3.0])
    assert threshold(p).tolist() == [1.0, -1.0, 1.0, -1.0]
