"""Repeat the two reduced-scale comparisons of RESULTS.md with several seeds.

The first runs used one seed per condition; the thesis uses 30. Prints how many
runs reach the global optimum, with and without learning.

Usage: OMP_NUM_THREADS=1 python check_seeds.py --seeds 30 --workers 30
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from prosser import correlated_behaviours, environment_selection
from prosser.landscapes import global_optimum_fitness, mc_constraints, mc_target

LANDSCAPE = {"cb": (5, 5), "es": (3, 4)}  # (blocks, traits per block), as in RESULTS.md


def run(job: tuple[str, bool, int]) -> tuple[tuple[str, bool, int], list[float]]:
    model, with_learning, seed = job
    blocks, size = LANDSCAPE[model]
    C = mc_constraints(blocks, size)
    if model == "cb":
        result = correlated_behaviours.evolve(
            blocks, size, 4000, C, eta=150, d=3e-3, with_learning=with_learning, seed=seed, log_every=100)
    else:
        result = environment_selection.evolve(
            blocks, size, 1500, C, m_envs=15, eta=15, d=1e-4, with_learning=with_learning, seed=seed, log_every=50)
    return job, [float(x) for x in result.thresholded_fitness]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [(m, l, s) for m in LANDSCAPE for l in (True, False) for s in range(1, args.seeds + 1)]
    with Pool(args.workers) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    for model, (blocks, size) in LANDSCAPE.items():
        C = mc_constraints(blocks, size)
        optimum = global_optimum_fitness(mc_target(blocks, size), C)
        for with_learning in (True, False):
            fits = np.array([f for (m, l, _), f in rows if m == model and l == with_learning])
            at_optimum = np.isclose(fits, optimum, atol=0.01)
            final = fits[:, -1]
            print(f"{model} learning={with_learning}: n={len(fits)} optimum={optimum:.2f} "
                  f"final median {np.median(final):.1f} (range {final.min():.1f}-{final.max():.1f}); "
                  f"optimum reached at some logged generation {at_optimum.any(1).sum()}, at the end {at_optimum[:, -1].sum()}; "
                  f"within 5% of it at the end {(final >= 0.95 * optimum).sum()}")


if __name__ == "__main__":
    main()
