"""Modular Constraints (MC) and Concentric Squares (CS) fitness landscapes,
and the shared fitness function -- Prosser (2022), Chapter 4 and Section 5.3.4.

Both landscapes are building-block problems: locally optimal sub-solutions
(within a block, or within a local neighbourhood) exist, but only the right
global combination of sub-solutions reaches one of the two globally optimal
fitnesses (the target phenotype and its sign-flipped complement).
"""

from __future__ import annotations

import numpy as np


def mc_target(n_blocks: int, block_size: int) -> np.ndarray:
    """Target phenotype t for the Modular Constraints problem (p.80):
    blocks of `block_size` alternate sign. Uses 0-indexed trait positions --
    the thesis's own formula is written with 1-indexed i, but that produces
    non-uniform signs within a block; 0-indexing is what actually reproduces
    the clean alternating blocks described in the text and Figure 4.1."""
    n = n_blocks * block_size
    k = block_size
    idx = np.arange(0, n)
    return np.where((idx % (2 * k)) >= k, 1.0, -1.0)


def mc_constraints(n_blocks: int, block_size: int, p: float = 0.01) -> np.ndarray:
    """Constraints matrix C for the Modular Constraints problem (p.81):
    strong (1) connections within a block, weak positive/negative (+-p)
    connections between blocks depending on target-sign agreement."""
    n = n_blocks * block_size
    k = block_size
    t = mc_target(n_blocks, block_size)
    idx = np.arange(0, n)
    dist = np.abs(idx[:, None] - idx[None, :])
    same_sign = t[:, None] == t[None, :]
    C = np.full((n, n), -p)
    C[same_sign & (dist > k)] = p
    C[same_sign & (dist < k)] = 1.0
    return C


def cs_target_image(side: int) -> np.ndarray:
    """side x side image of concentric alternating-sign square rings, outer
    ring = +1 (Figure 4.3(I))."""
    r = np.arange(side)[:, None] * np.ones((1, side))
    c = np.ones((side, 1)) * np.arange(side)[None, :]
    ring = np.minimum.reduce([r, c, side - 1 - r, side - 1 - c]).astype(int)
    return np.where(ring % 2 == 0, 1.0, -1.0)


def cs_target(side: int) -> np.ndarray:
    """Target phenotype t: the concentric-squares image, flattened row by
    row (p.83)."""
    return cs_target_image(side).flatten()


def cs_constraints(side: int) -> np.ndarray:
    """Constraints matrix C for the Concentric Squares problem (p.83):
    self-connection 1, sign-product connection to the 4 grid neighbours
    (up/down/left/right), 0 otherwise -- purely local, unlike MC."""
    n = side * side
    t = cs_target(side)
    idx = np.arange(1, n + 1)
    row_of = (idx - 1) // side

    i = idx[:, None]
    j = idx[None, :]
    same_row = row_of[:, None] == row_of[None, :]

    C = np.zeros((n, n))
    vertical = (i == j - side) | (i == j + side)
    horizontal = ((i == j + 1) | (i == j - 1)) & same_row
    neighbour = vertical | horizontal
    C[neighbour] = (t[:, None] * t[None, :])[neighbour]
    np.fill_diagonal(C, 1.0)
    return C


def fitness(p: np.ndarray, C: np.ndarray, noise: float = 0.0, rng: np.random.Generator | None = None) -> float:
    """w function (eq. 5.6): w = p C p^T + y, y a uniform noise term."""
    y = 0.0
    if noise:
        y = rng.uniform(-noise, noise)
    return float(p @ C @ p) + y


def threshold(p: np.ndarray) -> np.ndarray:
    """theta function (eq. 5.8): elementwise sign, ties -> +1."""
    return np.where(p >= 0, 1.0, -1.0)


def thresholded_fitness(p: np.ndarray, C: np.ndarray, noise: float = 0.0, rng: np.random.Generator | None = None) -> float:
    """w' function (eq. 5.7): fitness of the sign-thresholded phenotype,
    used for reporting/comparison across runs with non-comparable magnitudes."""
    return fitness(threshold(p), C, noise, rng)


def global_optimum_fitness(t: np.ndarray, C: np.ndarray) -> float:
    """Fitness of the target phenotype t (its sign-flipped complement -t
    shares this value by construction, since w is quadratic in p)."""
    return fitness(t, C)
