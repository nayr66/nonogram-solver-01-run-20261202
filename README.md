# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/nayr66/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/nayr66/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for make.fun's nonogram-solver-01: exact line solving with
depth-first search for small dense puzzles, and loopy belief propagation with
decimation for large loose ones.

Line solving uses an exact forward/backward feasibility DP per row and column;
when only a few cells remain unknown, depth-first search over line solving
finishes the puzzle. Large loose puzzles are handled by belief propagation:
each cell sits in one row factor and one column factor, line messages come
from a weighted counting DP over block placements, and the most confident
cells are fixed in batches until exact search can close the rest. A
min-conflicts local search with an exact residual repair is the last resort.
All budgets count work (DP cells, search nodes, steps), never the clock, and
random choices come from a PRNG seeded by the puzzle text, so two runs on one
set write the same bytes.

Run locally on the practice set:

    mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
