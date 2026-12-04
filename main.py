#!/usr/bin/env python3
"""Neurosymbolic Diagonal Sudoku solver (text input only).

  python main.py                           # solve examples/inputs/standard_classic.txt (rules from its "# variant:" line)
  python main.py demo [FILE]               # check validity, neurosymbolic solve: check, first conflict, backtrack (--brute: no network)
  python main.py solve-board FILE          # FILE in the format  board = [[6,_,_,...], ...]  (_ = blank)
  python main.py random [--clues 30]       # random puzzle (printed in the input format) and its solution
  python main.py diagnose FILE             # the clues contradict each other: which ones are wrong?
  python main.py export-cnf FILE           # print the puzzle as DIMACS CNF for any SAT solver
  python main.py train                     # regenerate data and retrain the network (about an hour on 8 cores)
  python main.py --variant standard ...    # classic rules instead of diagonal
Options for solve-board / random:  --mode {plain,guided,hints,both}  (default: both)
                                   --explain   show an unsatisfied condition (conflict) and why the search cannot go on
                                   --certify   prove uniqueness and verify the proof with an independent checker
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models" / "gnn.pt"
TUNED = ROOT / "results" / "tune_solver.json"
DEFAULT_INPUT = str(ROOT / "examples" / "inputs" / "standard_classic.txt")


def tuned_parameters():
    return json.loads(TUNED.read_text())["best"] if TUNED.exists() else {}


def load_guide():
    from sudoku_ns.gnn import GNNGuide
    if not MODEL.exists():
        sys.exit(f"{MODEL} is missing: run `python main.py train` (or use --mode plain)")
    return GNNGuide.load(MODEL, tuned_parameters().get("steps"))


def solve_and_report(grid, mode, variant, truth=None, explain=False, certify=False):
    from sudoku_ns import generator as G
    from sudoku_ns.neurosym import NeuroSymbolicSolver
    guide = load_guide() if mode != "plain" else None
    best = tuned_parameters()
    ns = NeuroSymbolicSolver(guide, best.get("tau", 0.9), best.get("scale", 1.0))
    res = ns.solve(grid, mode, check_unique=True)
    from sudoku_ns import encoding as E
    count = E.solutions_text(E.count_solutions(grid))
    print(f"\nnumber of solutions: {count}")
    if res.solution is None:
        print(f"\nUNSAT: the givens contradict the {variant} Sudoku rules"
              + (" (try --variant standard)" if variant == "diagonal" else "")
              + "\nTo find the wrong clue(s): python main.py diagnose FILE")
        return
    print("\nSolution:"); print(G.pretty(res.solution))
    base = ns.solve(grid, "plain")
    print(f"\nunique solution: {res.unique}" + (f" | matches generator: {res.solution == truth}" if truth else ""))
    print(f"mode={mode}: decisions={res.decisions} conflicts={res.conflicts} solver-calls={res.rounds} "
          f"hints used={res.hints_used} dropped (wrong)={res.hints_dropped} time={res.time:.3f}s")
    print(f"plain CDCL : decisions={base.decisions} conflicts={base.conflicts} time={base.time:.3f}s")
    if explain:
        from sudoku_ns.explain import explain_run
        print(explain_run(grid, res.solution))
    if certify:
        from sudoku_ns.proof import certify_unique
        unsat, n, checked = certify_unique(grid, res.solution)
        if unsat:
            print(f"\nuniqueness certificate: {n} learned clauses, independent RUP check "
                  f"{'PASSED' if checked else 'FAILED'}")
        else:
            print("\nno uniqueness certificate: the puzzle has more than one solution")


def diagnose_and_report(grid, variant):
    from sudoku_ns import generator as G
    from sudoku_ns.diagnose import diagnose
    where = lambda i: f"r{i // 9 + 1}c{i % 9 + 1}"
    guide = load_guide() if MODEL.exists() else None
    diags, conflicts, calls = diagnose(grid, guide, max_size=2)
    if not conflicts:
        print(f"\nThe clues are consistent with the {variant} rules: nothing to diagnose.")
        return
    print(f"\nThe clues contradict the {variant} rules. Minimal conflict sets found ({len(conflicts)}):")
    for c in conflicts[:3]:
        print("  not all of: " + ", ".join(f"{where(i)}={grid[i]}" for i in c))
    if not diags:
        print("No diagnosis with at most 2 wrong clues.")
        return
    print(f"\n{len(diags)} diagnoses (<= 2 clues), most plausible first  [{calls} SAT calls]:")
    for k, d in enumerate(diags[:5], 1):
        wrong = ", ".join(f"{where(i)}={grid[i]} (should be {d.solution[i]}{'' if d.unique else '?'})"
                          for i in d.cells)
        print(f"  {k}. {wrong:55s} {'unique solution' if d.unique else 'several solutions'}"
              + (f", suspicion {d.neural:.1f}" if guide else ""))
    print("\nSolution under diagnosis 1:")
    print(G.pretty(diags[0].solution))


def input_variant(path):
    """The `# variant:` line of an input file, if any."""
    if path != "-" and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip().lower().replace(" ", "").startswith("#variant:"):
                return line.split(":", 1)[1].split()[0].lower()
    return "diagonal"


def read_board(path):
    from sudoku_ns import generator as G
    try:
        text = sys.stdin.read() if path == "-" else Path(path).read_text()
    except OSError:
        sys.exit(f"Input file not found: {path}\n"
                 f"Give a board file in the board = [[...]] format, e.g.\n"
                 f"  python3 main.py solve-board examples/inputs/standard_classic.txt\n"
                 f"or run with no arguments to use the default input.")
    try:
        return G.parse_board_list(text)
    except ValueError as e:
        sys.exit(f"Invalid input file: {e}\nExpected format (see examples/inputs/standard_classic.txt):\n"
                 "board = [\n    [6, _, _, _, 9, 8, _, _, 4],\n    ... 9 rows ...\n]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--variant", choices=["diagonal", "standard"], default=None,
                    help="rules; default: the file's `# variant:` line, else diagonal")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("solve-board"); b.add_argument("file", nargs="?", default=DEFAULT_INPUT)
    r = sub.add_parser("random"); r.add_argument("--clues", type=int, default=0, help="0 = minimal puzzle")
    r.add_argument("--seed", type=int, default=None)
    for p in (b, r):
        p.add_argument("--mode", choices=["plain", "guided", "hints", "both"], default="both")
        p.add_argument("--explain", action="store_true", help="show unsatisfied conditions (conflicts) and why")
        p.add_argument("--certify", action="store_true", help="verify a uniqueness proof")
    for name in ("diagnose", "export-cnf"):
        sub.add_parser(name).add_argument("file")
    sub.add_parser("train")
    m = sub.add_parser("demo"); m.add_argument("file", nargs="?", default=DEFAULT_INPUT)
    m.add_argument("--brute", action="store_true", help="box-by-box backtracking without the network")
    a = ap.parse_args()
    if a.cmd is None:
        a.cmd, a.file, a.mode, a.explain, a.certify = "solve-board", DEFAULT_INPUT, "both", False, False
    if a.variant is None:
        a.variant = input_variant(a.file) if getattr(a, "file", None) else "diagonal"
    if a.variant not in ("diagonal", "standard"):
        sys.exit("variant must be 'diagonal' or 'standard'")
    os.environ["SUDOKU_VARIANT"] = a.variant          # must precede importing sudoku_ns

    if a.cmd == "train":
        for step in (["make_data.py"], ["tune.py", "final"]):
            subprocess.run([sys.executable, str(ROOT / "experiments" / step[0]), *step[1:]], check=True,
                           env={**os.environ, "SUDOKU_VARIANT": "diagonal"})
        return
    from sudoku_ns import generator as G
    if a.cmd == "random":
        puz, truth = G.random_puzzle(random.Random(a.seed), a.clues)
        print(f"Random {a.variant} puzzle ({sum(1 for x in puz if x)} clues):"); print(G.pretty(puz))
        print("\nAs an input file:"); print(G.grid_to_list_text(puz))
        solve_and_report(puz, a.mode, a.variant, truth, a.explain, a.certify)
        return
    grid = read_board(a.file)
    if a.cmd == "export-cnf":
        from sudoku_ns import encoding as E
        from sudoku_ns.proof import to_dimacs
        clauses = E.base_clauses(True) + [[v] for v in E.givens_to_assumptions(grid)]
        print(to_dimacs(clauses, comment=f"{a.variant} sudoku, var = 81r+9c+d"), end="")
        return
    print(f"Input ({a.variant} rules):"); print(G.pretty(grid))
    if a.cmd == "demo":
        from sudoku_ns.trace import run, run_neurosymbolic
        if a.brute:
            run(grid)
        else:
            best = tuned_parameters()
            run_neurosymbolic(grid, load_guide(), best.get("tau", 0.9), best.get("scale", 1.0))
        return
    if a.cmd == "diagnose":
        diagnose_and_report(grid, a.variant)
    else:
        solve_and_report(grid, a.mode, a.variant, None, a.explain, a.certify)


if __name__ == "__main__":
    main()
