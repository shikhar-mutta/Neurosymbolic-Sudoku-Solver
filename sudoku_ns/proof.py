"""Checkable certificates for the solver's negative answers (resolution reasoning).

Every clause learned by CDCL is obtained by resolution, so it has the RUP property (reverse unit
propagation): assuming all its literals false and propagating over the earlier clauses yields a
conflict.  The checker below is deliberately independent of the solver (its own unit propagation,
no heuristics).  If every learned clause is RUP and finally unit propagation alone derives the
empty clause, the formula really is unsatisfiable, whatever bugs the solver may have.

Uniqueness certificate = UNSAT proof of  rules + givens + "not this solution".
"""
from __future__ import annotations

from .encoding import base_clauses, var
from .sat import CDCLSolver


class RupChecker:
    def __init__(self, clauses):
        self.clauses: list[list[int]] = []
        self.occ: dict[int, list[int]] = {}          # literal -> clauses containing it
        self.units: list[int] = []
        self.empty = False
        for c in clauses:
            self.add(c)

    def add(self, clause):
        c = list(dict.fromkeys(clause))
        if not c:
            self.empty = True
            return
        if len(c) == 1:
            self.units.append(c[0])
        for l in c:
            self.occ.setdefault(l, []).append(len(self.clauses))
        self.clauses.append(c)

    def propagates_to_conflict(self, assumed) -> bool:
        true: set[int] = set()
        queue = list(assumed) + self.units
        while queue:
            l = queue.pop()
            if l in true:
                continue
            if -l in true:
                return True
            true.add(l)
            for ci in self.occ.get(-l, ()):
                unassigned = None
                for q in self.clauses[ci]:
                    if q in true:
                        break
                    if -q not in true:
                        if unassigned is not None:
                            break
                        unassigned = q
                else:
                    if unassigned is None:
                        return True
                    queue.append(unassigned)
        return False

    def check_proof(self, learned) -> bool:
        """Verify a refutation: each learned clause is RUP, then the empty clause follows."""
        for c in learned:
            if not self.propagates_to_conflict([-l for l in c]):
                return False
            self.add(c)
        return self.empty or self.propagates_to_conflict([])


def certify_unsat(clauses) -> tuple[bool, int, bool]:
    """Solve ``clauses`` with proof logging; return (is_unsat, proof_length, proof_checked)."""
    s = CDCLSolver(729)
    s.proof = []
    for c in clauses:
        s.add_clause(c)
    if s.solve():
        return False, len(s.proof), False
    return True, len(s.proof), RupChecker(clauses).check_proof(s.proof)


def certify_unique(grid, solution) -> tuple[bool, int, bool]:
    clauses = base_clauses(True)
    clauses += [[var(i // 9, i % 9, d)] for i, d in enumerate(grid) if d]
    clauses.append([-var(i // 9, i % 9, d) for i, d in enumerate(solution)])
    return certify_unsat(clauses)


def to_dimacs(clauses, n_vars: int = 729, comment: str = "") -> str:
    head = [f"c {comment}"] if comment else []
    head.append(f"p cnf {n_vars} {len(clauses)}")
    return "\n".join(head + [" ".join(map(str, c)) + " 0" for c in clauses]) + "\n"
