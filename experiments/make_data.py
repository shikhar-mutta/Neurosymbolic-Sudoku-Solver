"""Generate the puzzle datasets used for training and evaluation (diagonal rules).

Usage: python experiments/make_data.py        -> data/puzzles.npz   (a few minutes; needs python-sat)
The three splits use disjoint seed ranges: train (fit), val (choose parameters), test (report).
"""
import random
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from pysat.solvers import Solver

from sudoku_ns import encoding as E

SPLITS = {"train": (20000, 0), "val": (400, 10_000_000), "test": (1000, 20_000_000)}


def one(seed):
    """Random unique puzzle.  MiniSat does the uniqueness checks (bulk generation only)."""
    rng = random.Random(seed)
    clues = 0 if rng.random() < 0.35 else rng.randint(24, 40)      # 0 = minimal puzzle
    with Solver(name="m22", bootstrap_with=E.base_clauses(True)) as s:
        row = rng.sample(range(1, 10), 9)                          # random first row + phases
        s.set_phases([v if rng.random() < 0.2 else -v for v in range(1, 730)])
        if not s.solve([E.var(0, c, d) for c, d in enumerate(row)]):
            s.solve()
        true = [v for v in s.get_model()[:729] if v > 0]
        sol = [E.decode(v)[2] for v in true]
        s.add_clause([-v for v in true])                           # "some other solution"
        keep, n = [True] * 81, 81
        for i in rng.sample(range(81), 81):
            if clues and n <= clues:
                break
            keep[i] = False
            if s.solve([true[j] for j in range(81) if keep[j]]):   # a second solution exists
                keep[i] = True
            else:
                n -= 1
    return [sol[i] if keep[i] else 0 for i in range(81)], sol


if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    out = {}
    with Pool() as pool:
        for name, (n, base) in SPLITS.items():
            pairs = pool.map(one, range(base, base + n), chunksize=50)
            out[f"{name}_x"] = np.array([p for p, _ in pairs], dtype=np.int8)
            out[f"{name}_y"] = np.array([s for _, s in pairs], dtype=np.int8)
            print(name, n, "done", flush=True)
    np.savez_compressed(ROOT / "data" / "puzzles.npz", **out)
