"""Which clue is wrong?  Consistency-based diagnosis of noisy puzzles (Reiter's method).

The rules are the system description (hard clauses); each given is an *assumable* ("this clue was
copied correctly").  If rules + givens are unsatisfiable, a *conflict set* is a set of givens that
cannot all be correct (an UNSAT core, shrunk to minimality) and a *diagnosis* is a minimal set of
givens whose removal restores consistency = a minimal hitting set of all conflict sets.

Many diagnoses are usually consistent, so they are ranked:
  cardinality : fewer wrong clues first (ties arbitrary)
  unique      : + prefer a diagnosis after which the puzzle has exactly one solution
  neural      : + abductive score: how improbable the network finds the removed digits
  full        : unique first, then the network's score
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .encoding import build_solver, decode, model_to_grid, var

RANKINGS = ("cardinality", "unique", "neural", "full")


def _lit(i: int, d: int) -> int:
    return var(i // 9, i % 9, d)


@dataclass
class Diagnosis:
    cells: tuple[int, ...]              # givens judged wrong
    unique: bool                        # exactly one solution once they are removed
    solution: list[int]                 # a solution once they are removed
    neural: float = 0.0                 # sum of -log P(removed digit); larger = more suspicious


class Diagnoser:
    def __init__(self, grid):
        self.grid = list(grid)
        self.givens = [i for i, d in enumerate(self.grid) if d]
        self.s = build_solver(True)
        self.calls = 0

    def _sat(self, cells) -> bool:
        self.calls += 1
        return self.s.solve([_lit(i, self.grid[i]) for i in cells])

    def conflict_set(self, removed: frozenset) -> list[int] | None:
        """A minimal conflicting set of givens that avoids ``removed``; None if consistent."""
        if self._sat([i for i in self.givens if i not in removed]):
            return None
        core = [decode(l)[0] * 9 + decode(l)[1] for l in self.s.core]
        for c in list(core):                                       # deletion-based minimisation
            trial = [x for x in core if x != c]
            if c in core and not self._sat(trial):
                core = trial
        return core

    def diagnoses(self, max_size: int = 2) -> tuple[list[tuple[int, ...]], list[list[int]]]:
        """Breadth-first hitting-set tree: all minimal diagnoses with at most ``max_size`` clues."""
        found: list[frozenset] = []
        conflicts: list[list[int]] = []
        frontier = [frozenset()]
        seen = set(frontier)
        for depth in range(max_size + 1):
            nxt = []
            for node in frontier:
                if any(f <= node for f in found):
                    continue
                conf = next((c for c in conflicts if not node & set(c)), None)
                if conf is None:
                    conf = self.conflict_set(node)
                    if conf is None:
                        found.append(node)
                        continue
                    conflicts.append(conf)
                if depth == max_size:
                    continue
                for c in conf:
                    child = node | {c}
                    if child not in seen:
                        seen.add(child)
                        nxt.append(child)
            frontier = nxt
        return [tuple(sorted(f)) for f in found], conflicts

    def examine(self, cells: tuple[int, ...]) -> Diagnosis:
        kept = [i for i in self.givens if i not in cells]
        ass = [_lit(i, self.grid[i]) for i in kept]
        ass_ok = self.s.solve(ass)
        assert ass_ok
        sol = model_to_grid(self.s.model)
        true_vars = [v for v in range(1, 730) if self.s.model[v] == 1]
        return Diagnosis(cells, self.s.is_unique_given(ass, true_vars), sol)


def neural_scores(grid, diags: list[Diagnosis], guide) -> None:
    for dg in diags:
        reduced = [0 if i in dg.cells else d for i, d in enumerate(grid)]
        P = guide.predict(reduced)
        dg.neural = sum(-math.log(max(float(P[i, grid[i] - 1]), 1e-9)) for i in dg.cells) / max(len(dg.cells), 1)


def rank(diags: list[Diagnosis], how: str, rng: np.random.Generator | None = None) -> list[Diagnosis]:
    tie = (rng or np.random.default_rng(0)).random(len(diags))
    keys = {"cardinality": lambda k, d: (len(d.cells), tie[k]),
            "unique": lambda k, d: (len(d.cells), not d.unique, tie[k]),
            "neural": lambda k, d: (len(d.cells), -d.neural, tie[k]),
            "full": lambda k, d: (len(d.cells), not d.unique, -d.neural, tie[k])}
    return [d for _, d in sorted(enumerate(diags), key=lambda kv: keys[how](*kv))]


def diagnose(grid, guide=None, max_size: int = 2, how: str = "full"):
    """Return (ranked diagnoses, conflict sets, number of SAT calls)."""
    dz = Diagnoser(grid)
    cells, conflicts = dz.diagnoses(max_size)
    diags = [dz.examine(c) for c in cells if c]
    if guide is not None:
        neural_scores(grid, diags, guide)
    return rank(diags, how), conflicts, dz.calls
