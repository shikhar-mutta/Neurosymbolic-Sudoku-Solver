# Neurosymbolic Sudoku Solver

AID 851 Machine Reasoning project. A constraint-graph neural network proposes, a from-scratch CDCL SAT
solver decides, and clues that contradict each other are diagnosed.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Use

```bash
python main.py                                             # solve the default example
python main.py demo                                        # default file, neurosymbolic: check, first conflict, backtrack, solution (--brute: no network)
python main.py solve-board FILE --explain --certify        # explain conflicts, verify uniqueness proof
python main.py random --clues 28
python main.py diagnose examples/inputs/noisy_diagonal.txt # which clue is wrong?
python main.py export-cnf FILE > puzzle.cnf                # DIMACS
python -m pytest -q
```

Input format: `board = [[6, _, ...], ... 9 rows]`; an optional `# variant: standard|diagonal` comment selects the rules.

Report: [report/MT2025114.pdf](report/MT2025114.pdf) · Slides: [presentation/](presentation/)

## Layout

| Path | Content |
|---|---|
| `sudoku_ns/sat.py` | CDCL solver (DPLL mode, assumptions, UNSAT cores, proof log) |
| `sudoku_ns/encoding.py`, `fol.py` | CNF encodings; first-order rules grounded to CNF |
| `sudoku_ns/gnn.py` | neural module, fuzzy t-norm losses |
| `sudoku_ns/neurosym.py` | guidance, hints, core-guided repair |
| `sudoku_ns/diagnose.py` | diagnosis of wrong clues |
| `sudoku_ns/proof.py` | independent proof checker, DIMACS export |
| `sudoku_ns/explain.py` | conflicts in plain language |
| `sudoku_ns/csp.py`, `neural.py` | baselines: backtracking, MLP |

## Reproduce the report

```bash
python experiments/make_data.py          # data/puzzles.npz
python experiments/tune.py neural        # parameter sweep (validation split)
python experiments/tune.py final         # models/gnn.pt
python experiments/tune.py solver        # solver / interface parameters
python experiments/run_experiments.py    # test-split results and figure
cd report && latexmk -pdf main.tex
```
