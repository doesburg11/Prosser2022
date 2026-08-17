# Results

Validation runs performed at reduced scale relative to the thesis's own
experiments (Chapter 6 and 7 use up to 10,000-250,000 generations, 30 seeds
per condition, at `n=100` for Correlated Behaviours and `n=60` for
Environment Selection). The goal here was to confirm the implementation
reproduces the *qualitative* headline finding of each model — not to
reproduce every published figure at paper scale, which for the Environment
Selection model specifically would be a multi-hour-per-seed undertaking
(see "Performance" in `README.md`).

All runs below use the Modular Constraints (MC) problem, matching the
thesis's primary test problem for both models.

## Correlated Behaviours model

**Small scale** (`n_blocks=3, block_size=4` → n=12, global optimum = 48.96,
`eta=80`, `d=5e-3`, 1500 generations, seed 1):

| generation | with learning | without learning |
|---|---|---|
| 100 | 47.7 | 4.0 |
| 300 | 47.7 | 4.0 |
| 500 | 49.0 | 4.0 |
| 700 | 47.7 | 19.8 |
| 900 | 49.0 | 24.4 |
| 1100 | 49.0 | 23.8 |
| 1300 | 47.7 | 23.9 |
| 1500 | 49.0 | 4.0 |

With learning, fitness locks onto the near-optimal band (47.7-49.0, vs.
optimum 48.96) almost immediately and stays there. Without learning,
fitness wanders noisily across the 0-24 range for the whole run, never
approaching the optimum.

**Larger scale** (`n_blocks=5, block_size=5` → n=25, global optimum =
130.0, `eta=150`, `d=3e-3`, 4000 generations, seed 1):

| condition | final thresholded fitness | trace (last 5 log points) |
|---|---|---|
| with learning | **130.0 (exact global optimum)** | 113.2, 130.0, 130.0, 130.0, 130.0 |
| without learning | 4.96 | 44.6, 52.5, 29.9, 36.6, 5.0 |

With learning, the run converges to and holds the exact global optimum.
Without learning, fitness never stabilizes and ends the run well below
optimum — a clean reproduction of the thesis's **Baldwin Optimizing
Effect** (§6.4.1, Figure 6.4): learning doesn't just speed up evolution
here, it reaches fitness configurations evolution alone does not reliably
find on the same timescale.

## Environment Selection model

**Small scale** (`n_blocks=3, block_size=4` → n=12, global optimum =
48.96, `m_envs=15`, `eta=15`, `d=1e-4`, 1500 generations, seed 1):

| generation | with learning | without learning |
|---|---|---|
| 100 | 35.7 | 24.4 |
| 300 | 49.0 | 7.9 |
| 500 | 35.7 | 16.0 |
| 700 | 35.7 | 4.0 |
| 900 | 36.0 | 8.1 |
| 1100 | 47.7 | 20.2 |
| 1300 | 47.7 | 49.0 |
| 1500 | 47.7 | 23.9 |

With learning, fitness reaches a high plateau (mostly 35.7-49.0) markedly
faster and more consistently than without. Notably, the no-learning run
*does* spike to the exact optimum once (generation ~1400) — consistent
with the thesis's finding that Environment Selection shows a **Baldwin
Expediting Effect** (learning accelerates evolution, §7.4.1) but not a
full Optimizing Effect: evolution alone can still stumble onto the global
optimum, just less reliably and more slowly (§7.5.1 discusses why this
model's assimilation looks different from Correlated Behaviours' — the
two mechanisms operate in different causal spaces).

## What this does and doesn't establish

These runs are a correctness check on the implementation against the
thesis's qualitative claims, at a scale small enough to run in seconds to
minutes rather than hours. They are not a claim of having reproduced the
thesis's specific published numbers (generation counts to reach 100%
reliability, exact percentage-reaching-optimum curves, etc.), which would
require running at the thesis's own scale and seed count. `run_cb.py` and
`run_es.py` accept the paper's own parameter values directly
(`--n-blocks 10 --block-size 10` etc.) for anyone who wants to attempt
that.
