"""Run the Correlated Behaviours model (Prosser 2022, Chapter 6).

Usage:
    python run_cb.py --problem mc --n-blocks 10 --block-size 10 \\
        --generations 10000 --with-learning --seed 1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from prosser.correlated_behaviours import evolve
from prosser.landscapes import cs_constraints, mc_constraints


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=["mc", "cs"], default="mc")
    parser.add_argument("--n-blocks", type=int, default=10, help="MC problem: number of blocks.")
    parser.add_argument("--block-size", type=int, default=10, help="MC problem: traits per block.")
    parser.add_argument("--side", type=int, default=10, help="CS problem: grid side length.")
    parser.add_argument("--p", type=float, default=0.01, help="MC problem: between-block constraint strength.")
    parser.add_argument("--generations", type=int, default=10_000)
    parser.add_argument("--eta", type=int, default=300, help="Learning trials per generation.")
    parser.add_argument("--d", type=float, default=3e-3, help="Mutation magnitude bound.")
    parser.add_argument("--with-learning", dest="with_learning", action="store_true")
    parser.add_argument("--no-learning", dest="with_learning", action="store_false")
    parser.set_defaults(with_learning=True)
    parser.add_argument("--connection-density", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.problem == "mc":
        C = mc_constraints(args.n_blocks, args.block_size, p=args.p)
        n_blocks, block_size = args.n_blocks, args.block_size
    else:
        C = cs_constraints(args.side)
        n_blocks, block_size = 1, args.side * args.side

    result = evolve(
        n_blocks, block_size, args.generations, C,
        eta=args.eta, d=args.d, with_learning=args.with_learning,
        seed=args.seed, log_every=args.log_every,
        connection_density=args.connection_density,
    )

    out_path = Path(args.out) if args.out else Path(f"cb_{args.problem}_learn{args.with_learning}_seed{args.seed}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "thresholded_fitness"])
        writer.writerows(zip(result.generations, result.thresholded_fitness))

    print(f"Final thresholded fitness: {result.thresholded_fitness[-1]:.2f}")
    print(f"Log written to: {out_path}")


if __name__ == "__main__":
    main()
