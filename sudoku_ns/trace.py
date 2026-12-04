"""Demonstration run: check the board, solve it (neurosymbolic or brute force), show the first conflict."""
from __future__ import annotations

import textwrap

from .csp import UNITS
from .diagnose import Diagnoser
from .encoding import count_solutions, decode, solutions_text, solve_grid
from .explain import _NAMES, _common_units, cell, describe_reason, describe_violation, lit_text
from .generator import pretty
from .neurosym import _solve_core


def _at(i):
    return cell(i // 9, i % 9)


def _variant() -> str:
    return "DIAGONAL" if len(UNITS) > 27 else "STANDARD"


def _rule_places() -> str:
    return "row, column, box or diagonal" if len(UNITS) > 27 else "row, column or box"


def _not_solvable():
    print(f"\nRESULT: this board is NOT SOLVABLE as a {_variant()} Sudoku,"
          "\nbecause its givens and the clauses cannot all be satisfied together.")


def _blocker(grid, i, d):
    """Why empty-or-filled box i cannot take digit d, judged from the givens alone (None: it can)."""
    if grid[i]:
        return None if grid[i] == d else f"{_at(i)} already holds {grid[i]}"
    for name, unit in zip(_NAMES, UNITS):
        if i in unit:
            for j in unit:
                if grid[j] == d:
                    return f"{_at(j)}={d} is in the same {name.removeprefix('the ').rstrip(' 0123456789')}"
    return None


def _false_clause(grid):
    """An 'at least one' clause that the givens falsify directly: (title, [(option, why not)])."""
    for name, unit in zip(_NAMES, UNITS):
        for d in range(1, 10):
            why = [(f"{_at(i)}={d}", _blocker(grid, i, d)) for i in unit]
            if all(w for _, w in why):
                return f"{name} must contain the digit {d}", why
    for i in range(81):
        if not grid[i]:
            why = [(f"{_at(i)}={d}", _blocker(grid, i, d)) for d in range(1, 10)]
            if all(w for _, w in why):
                return f"box {_at(i)} must contain some digit", why
    return None


def explain_unsolvable(grid):
    """Print the reason: the smallest conflicting set of givens and, if direct, the false clause."""
    _, conflicts = Diagnoser(grid).diagnoses(max_size=1)
    smallest = min(conflicts, key=len)
    only = [d if i in smallest else 0 for i, d in enumerate(grid)]
    print("\nREASON: these givens cannot all be true together: "
          + ", ".join(f"{_at(i)}={grid[i]}" for i in sorted(smallest)))
    found = _false_clause(only) or _false_clause(grid)
    if found:
        title, why = found
        print(f"\nClause that is false ({title}):")
        print("  (" + " OR ".join(option for option, _ in why) + ")")
        print("Every part of it is false:")
        for option, reason in why:
            print(f"  {option} is impossible: {reason}")
    else:
        print("No single clause is false immediately; the contradiction follows from a longer chain\n"
              "of forced boxes starting at these givens.")


def validate(grid) -> bool:
    """Print the checks.  Returns True if the board has at least one solution."""
    errors = []
    for name, unit in zip(_NAMES, UNITS):
        for d in range(1, 10):
            where = [i for i in unit if grid[i] == d]
            if len(where) > 1:
                errors.append(f"digit {d} appears {len(where)} times in {name}: " + ", ".join(map(_at, where))
                              + f"\n    false clause: (NOT {_at(where[0])}={d} OR NOT {_at(where[1])}={d})")
    if errors:
        print(f"  Check 1, repeated digit in a {_rule_places()}: FOUND")
        for e in errors:
            print(f"  - {e}")
        _not_solvable()
        return False
    print(f"  Check 1, repeated digit in a {_rule_places()}: none")
    solution, _, _ = solve_grid(grid)
    if solution is None:
        print("  Check 2, can all clauses be satisfied together: NO")
        _not_solvable()
        explain_unsolvable(grid)
        return False
    print("  Check 2, can all clauses be satisfied together: YES")
    n = count_solutions(grid)
    print(f"\nRESULT: this board is SOLVABLE as a {_variant()} Sudoku"
          + f" (number of solutions: {solutions_text(n)}).")
    return True


def clause_checks(grid, i, d):
    """Check digit d in empty box i against each Sudoku clause: (clause name, clashing box or None)."""
    checks = [("Cell", None)]                       # the box is empty, so it cannot hold two digits
    for name, unit in zip(_NAMES, UNITS):
        if i in unit:
            kind = "Diagonal" if "diagonal" in name else name.split()[0].capitalize()
            hit = next((j for j in unit if j != i and grid[j] == d), None)
            checks.append((f"{kind}", hit))
    if len(UNITS) > 27 and all(kind != "Diagonal" for kind, _ in checks):
        checks.append(("Diagonal", -1))             # diagonal rules, but this box is on neither diagonal
    return checks


def _state(given, grid, current) -> str:
    """The board with * after digits filled by the program and ? in the box being tried."""
    lines = []
    for r in range(9):
        if r % 3 == 0 and r:
            lines.append("---------+----------+---------")
        row = ""
        for c in range(9):
            i = 9 * r + c
            if c % 3 == 0 and c:
                row += "| "
            text = "?" if i == current else (f"{grid[i]}{'' if given[i] else '*'}" if grid[i] else "_")
            row += f"{text:3s}"
        lines.append(row.rstrip())
    return "\n".join(lines)


def _print_state(given, grid, current):
    """How many boxes were filled before reaching ``current``, and the board at that moment."""
    filled = [j for j in range(81) if j != current and grid[j] and not given[j]]
    givens = sum(1 for x in given if x)
    print(f"\nBoxes filled by the program before reaching {_at(current)}: {len(filled)}")
    if filled:
        print(textwrap.fill(", ".join(f"{_at(j)}={grid[j]}" for j in filled), 90,
                            initial_indent="  ", subsequent_indent="  "))
    print(f"Given: {givens}, filled by program: {len(filled)}, still empty: {81 - givens - len(filled)}")
    print("\nCURRENT STATE (* = filled by the program, ? = box being tried):")
    print(_state(given, grid, current))


def _print_checks(i, d, checks):
    print(f"\nChecking the {len(checks)} clauses for {_at(i)}={d}:")
    for k, (kind, j) in enumerate(checks, 1):
        if j == -1:
            print(f"  {k}. {kind:8s} clause: does not apply ({_at(i)} is not on a diagonal)")
        elif j is None:
            print(f"  {k}. {kind:8s} clause: satisfied")
        elif j == i:
            print(f"  {k}. {kind:8s} clause: CONFLICT  {_at(i)} would also hold another digit")
        else:
            print(f"  {k}. {kind:8s} clause: CONFLICT  (NOT {_at(i)}={d} OR NOT {_at(j)}={d}) is false,"
                  f" because {_at(j)} already has {d}")


class _Search:
    def __init__(self, grid):
        self.grid = list(grid)
        self.given = list(grid)
        self.conflict_shown = False

    def show_conflict(self, i, d, checks):
        self.conflict_shown = True
        print(f"\nFIRST CONFLICT: trying {d} in box {_at(i)}")
        _print_state(self.given, self.grid, i)
        _print_checks(i, d, checks)
        print(f"\nBACKTRACK: remove {d} from {_at(i)} and try the next digit.")

    def fill(self) -> bool:
        if 0 not in self.grid:
            return True
        i = self.grid.index(0)          # next empty box, left to right, top to bottom
        for d in range(1, 10):
            checks = clause_checks(self.grid, i, d)
            if any(j is not None and j >= 0 for _, j in checks):
                if not self.conflict_shown:
                    self.show_conflict(i, d, checks)
                continue
            if not self.conflict_shown:
                print(f"Box {_at(i)}: put {d}, all clauses satisfied")
            self.grid[i] = d
            if self.fill():
                return True
            self.grid[i] = 0
        return False


def _clause_text(clause) -> str:
    return " OR ".join(lit_text(l) for l in clause)


def _clause_kinds(clause):
    """Which of the Sudoku clause families the violated clause belongs to (empty: a learned clause)."""
    cells = {decode(abs(l))[:2] for l in clause}
    digits = {decode(abs(l))[2] for l in clause}
    pair = len(clause) == 2 and all(l < 0 for l in clause)
    whole = len(clause) == 9 and all(l > 0 for l in clause)
    if (pair or whole) and len(cells) == 1:
        return {"Cell"}
    if (pair or whole) and len(digits) == 1:
        return {"Diagonal" if "diagonal" in u else u.split()[0].capitalize() for u in _common_units(cells)}
    return set()


class _Tracer:
    """Hook on the CDCL solver: describes the first conflict and counts the rest."""

    def __init__(self, grid):
        self.given = list(grid)
        self.shown = False
        self.conflicts = 0

    def on_conflict(self, s, confl, learnt, bt):
        self.conflicts += 1
        if self.shown:
            return
        self.shown = True
        clause = list(s.clauses[confl])
        pos = {l: k for k, l in enumerate(s.trail)}
        pair = len(clause) == 2 and all(l < 0 for l in clause)
        # the box "being tried" is the one in the violated clause that was filled last
        order = sorted(clause, key=lambda l: pos.get(-l, -1))
        r, c, d = decode(abs(order[-1]))
        i = 9 * r + c
        view = list(self.given)
        for l in s.trail:
            row, col, digit = decode(abs(l))
            j = 9 * row + col
            if l > 0 and not self.given[j] and not (pair and l == -order[-1]):
                view[j] = digit
        if pair:
            print(f"\nFIRST CONFLICT: trying {d} in box {_at(i)}")
            _print_state(self.given, view, i)
            other = decode(abs(order[0]))
            if 9 * other[0] + other[1] == i:             # two digits forced into one box
                checks = [(k, i if k == "Cell" else (-1 if j == -1 else None))
                          for k, j in clause_checks(view[:i] + [0] + view[i + 1:], i, d)]
            else:
                checks = clause_checks(view[:i] + [0] + view[i + 1:], i, d)
            _print_checks(i, d, checks)
        else:
            print("\nFIRST CONFLICT: a whole clause became false")
            _print_state(self.given, view, i)
            print(f"\nFalse clause: ({_clause_text(clause)})")
            meaning = describe_violation(clause) if _clause_kinds(clause) else "a clause learned earlier is violated"
            print(f"Meaning: {meaning}")
        print("\nWhy this happened:")
        for l in order:
            reason = s.reason[abs(l)]
            if reason is None:
                print(f"  {lit_text(-l)}   (chosen by the program)")
            elif s.level[abs(l)] > 0:
                print(f"  {describe_reason(-l, s.clauses[reason])}")
            else:
                print(f"  {lit_text(-l)}   (follows from the givens)")
        erased = sum(1 for l in s.trail[s.trail_lim[bt]:] if l > 0)
        what = f"remove {d} from {_at(i)}" if pair else "undo the last choices"
        print(f"\nBACKTRACK: {what}; go back from level {s.decision_level()} to level {bt}"
              f" ({erased} filled boxes erased).")
        print(f"Learned clause: ({_clause_text(learnt)})")
        print(f"Now forced: {lit_text(learnt[0])}")

    def on_hint_rejected(self, dropped, core):
        text = ", ".join(f"{_at(i)}={d}" for i, d in dropped)
        if not self.shown:
            self.shown = True
            print("\nFIRST CONFLICT: a network hint contradicts the clauses")
            print(f"These cannot all be true: {', '.join(lit_text(l) for l in core)}")
            print(f"BACKTRACK: drop the hint(s) {text} and solve again")


def run_neurosymbolic(grid, guide, tau: float = 0.9, scale: float = 1.0):
    print(f"\nSTEP 1: check whether the board can be solved ({_variant()} Sudoku rules)")
    if not validate(grid):
        return
    P = guide.predict(grid)
    blanks = [i for i in range(81) if not grid[i]]
    sure = sorted((i for i in blanks if P[i].max() >= tau), key=lambda i: -P[i].max())
    print("\nSTEP 2: fill the empty boxes (neural network proposes, SAT solver checks the clauses)\n")
    for i in sure[:5]:
        print(f"Box {_at(i)}: try {int(P[i].argmax()) + 1}, network confidence {float(P[i].max()):.4f}")
    if len(sure) > 5:
        print(f"... and {len(sure) - 5} more boxes with confidence >= {tau}")
    if not sure:
        print(f"The network has no box with confidence >= {tau}; it only guides the order of the search.")
    tracer = _Tracer(grid)
    res = _solve_core(list(grid), P, "both", tau, False, scale, tracer=tracer)
    if not tracer.shown:
        print("\nNo conflict happened.")
    right = sum(1 for i in blanks if int(P[i].argmax()) + 1 == res.solution[i])
    print(f"\nTotal conflicts: {tracer.conflicts}, hints rejected: {res.hints_dropped}, "
          f"network correct in {right} of {len(blanks)} empty boxes")
    print("\nSTEP 3: solved Sudoku")
    print(pretty(res.solution))


def run(grid):
    """Brute-force version: fill box by box without the network."""
    print(f"\nSTEP 1: check whether the board can be solved ({_variant()} Sudoku rules)")
    if not validate(grid):
        return
    print("\nSTEP 2: fill the empty boxes one at a time\n")
    s = _Search(grid)
    s.fill()
    if not s.conflict_shown:
        print("\nNo conflict happened.")
    print("\nSTEP 3: solved Sudoku")
    print(pretty(s.grid))
