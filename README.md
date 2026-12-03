# Nonogram solver

A from-scratch nonogram solver in a single `main.ts` (Node 22, standard
library only). One run solves a whole set of 10 puzzles: it reads
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty).

Method: exact line solving by forward/backward dynamic programming over
block placements, iterated to a fixed point; consensus probing (try an
unknown cell both ways, keep what both trials agree on); then
backtracking search, branching on a whole line's placements when the
line has few of them, otherwise on the cell whose fill probability
(row and column placement marginals combined) is most decided.

Deterministic by construction: no clock, no randomness, and every search
budget is counted in work units (line solves, placements, search nodes),
never in wall time — two runs on the same set produce byte-identical
output.

Run locally on the kit's practice set:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
