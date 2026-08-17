"""Run the Environment Selection model (Prosser 2022, Chapter 7).

Usage:
    python run_es.py --n-blocks 10 --block-size 6 --generations 10000 \\
        --with-learning --seed 1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from prosser.environment_selection import evolve
from prosser.landscapes import mc_constraints


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-blocks", type=int, default=10)
    parser.add_argument("--block-size", type=int, default=6)
    parser.add_argument("--p", type=float, default=0.01)
    parser.add_argument("--generations", type=int, default=10_000)
    parser.add_argument("--m-envs", type=int, default=20, help="Candidate environments explored per generation.")
    parser.add_argument("--eta", type=int, default=20, help="Behavioural-expression development steps.")
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--d", type=float, default=2e-5, help="Mutation magnitude bound.")
    parser.add_argument("--with-learning", dest="with_learning", action="store_true")
    parser.add_argument("--no-learning", dest="with_learning", action="store_false")
    parser.set_defaults(with_learning=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    C = mc_constraints(args.n_blocks, args.block_size, p=args.p)

    result = evolve(
        args.n_blocks, args.block_size, args.generations, C,
        m_envs=args.m_envs, eta=args.eta, tau=args.tau, d=args.d,
        with_learning=args.with_learning, seed=args.seed, log_every=args.log_every,
    )

    out_path = Path(args.out) if args.out else Path(f"es_learn{args.with_learning}_seed{args.seed}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "thresholded_fitness"])
        writer.writerows(zip(result.generations, result.thresholded_fitness))

    print(f"Final thresholded fitness: {result.thresholded_fitness[-1]:.2f}")
    print(f"Log written to: {out_path}")


if __name__ == "__main__":
    main()
