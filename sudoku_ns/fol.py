"""The rules as a first-order theory over finite sorts, grounded to CNF.

Sorts: Cell (81), Digit (1..9), Unit.  Predicates: Holds(Cell, Digit) and the fixed relation
In(Cell, Unit).  The theory is four universally quantified sentences:

  A1  forall c.                      exists d. Holds(c,d)
  A2  forall c, d1 != d2.            not Holds(c,d1) or not Holds(c,d2)
  A3  forall u, d.                   exists c in u. Holds(c,d)
  A4  forall u, d, c1 != c2 in u.    not Holds(c1,d) or not Holds(c2,d)

The domains are finite and there are no function symbols, so the Herbrand universe is finite:
replacing 'forall' by a conjunction and 'exists' by a disjunction over the domain gives an
equivalent propositional CNF (Herbrand's theorem).
"""
from __future__ import annotations

from itertools import combinations

from .config import units

CELLS = [(r, c) for r in range(9) for c in range(9)]
DIGITS = range(1, 10)


def holds(cell, d) -> int:
    """Herbrand-base atom Holds(cell, d) -> propositional variable."""
    r, c = cell
    return 81 * r + 9 * c + d


def ground() -> dict[str, list[list[int]]]:
    U = units()
    return {
        "A1": [[holds(c, d) for d in DIGITS] for c in CELLS],
        "A2": [[-holds(c, d1), -holds(c, d2)] for c in CELLS for d1, d2 in combinations(DIGITS, 2)],
        "A3": [[holds(c, d) for c in u] for u in U for d in DIGITS],
        "A4": [[-holds(c1, d), -holds(c2, d)] for u in U for d in DIGITS for c1, c2 in combinations(u, 2)],
    }


def ground_clauses() -> list[list[int]]:
    return [c for group in ground().values() for c in group]
