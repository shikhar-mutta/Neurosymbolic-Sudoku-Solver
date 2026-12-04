"""Neurosymbolic solving: neural proposals + CDCL verification with core-guided repair.

Modes
-----
plain   : CDCL only (baseline)
guided  : the network's probabilities set CDCL's initial branching order and polarity
hints   : the most confident predictions are *assumed* as hints; if they contradict the rules
          the solver returns an UNSAT core, the wrong hints in the core are dropped and the
          solver retries (core-guided repair of the network's output)
both    : hints + guided

The final answer is always a model of the Sudoku CNF under the givens, so it is correct
regardless of how bad the network is; the network only changes *how fast* it is found.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .encoding import build_solver, decode, model_to_grid, puzzle_units, var


@dataclass
class Result:
    solution: list[int] | None
    unique: bool | None = None
    mode: str = "plain"
    decisions: int = 0
    conflicts: int = 0
    rounds: int = 0                 # solver calls in the repair loop
    hints_used: int = 0
    hints_dropped: int = 0
    time: float = 0.0
    hint_cells: list[int] = field(default_factory=list)


def _solve_core(grid, P, mode, hint_conf, check_unique, scale: float = 1.0, tracer=None,
                **solver_kw):
    t0 = time.time()
    s = build_solver(True, **solver_kw)
    pu = puzzle_units(grid)                    # bit-mask pass over the givens
    if pu is None:                             # duplicate digit in a unit: UNSAT without search
        return Result(None, None, mode, 0, 0, 0, 0, 0, time.time() - t0)
    for l in pu:
        s.add_clause([l])
    givens = [var(i // 9, i % 9, d) for i, d in enumerate(grid) if d]
    if tracer is not None:                     # givens become facts, so only real choices are assumptions
        for v in givens:
            s.add_clause([v])
        givens, s.hook = [], tracer
    blanks = [i for i in range(81) if not grid[i]]
    if mode in ("guided", "both") and P is not None:
        ph, act = {}, {}
        for i in blanks:
            top = int(P[i].argmax())
            for d in range(9):
                v = var(i // 9, i % 9, d + 1)
                ph[v] = 1 if d == top else -1
                act[v] = scale * float(P[i, d])
        s.set_guidance(ph, act)
    hints: list[tuple[int, int]] = []          # (cell, digit) sorted by confidence
    if mode in ("hints", "both") and P is not None:
        order = sorted(blanks, key=lambda i: -P[i].max())
        hints = [(i, int(P[i].argmax()) + 1) for i in order if P[i].max() >= hint_conf]
    n_hints = len(hints)
    rounds = 0
    while True:
        rounds += 1
        ass = givens + [var(i // 9, i % 9, d) for i, d in hints]
        ok = s.solve(ass)
        if ok:
            sol = model_to_grid(s.model)
            uniq = None
            if check_unique:
                tv = [v for v in range(1, 730) if s.model[v] == 1]
                uniq = s.is_unique_given(givens, tv)
            return Result(sol, uniq, mode, s.stats.decisions, s.stats.conflicts, rounds,
                          n_hints, n_hints - len(hints), time.time() - t0, [i for i, _ in hints])
        bad = {decode(l)[0] * 9 + decode(l)[1] for l in s.core}
        kept = [(i, d) for i, d in hints if i not in bad]
        if len(kept) == len(hints):            # no hint in the core: givens themselves contradict
            return Result(None, None, mode, s.stats.decisions, s.stats.conflicts, rounds,
                          n_hints, n_hints - len(hints), time.time() - t0)
        if tracer is not None:
            tracer.on_hint_rejected([h for h in hints if h[0] in bad], s.core)
        hints = kept


class NeuroSymbolicSolver:
    def __init__(self, guide=None, hint_conf: float = 0.9, scale: float = 1.0):
        self.guide = guide
        self.scale = scale
        self.hint_conf = hint_conf

    def solve(self, grid, mode: str = "both", check_unique: bool = False) -> Result:
        P = self.guide.predict(grid) if (self.guide is not None and mode != "plain") else None
        return _solve_core(list(grid), P, mode if P is not None else "plain", self.hint_conf, check_unique, self.scale)
