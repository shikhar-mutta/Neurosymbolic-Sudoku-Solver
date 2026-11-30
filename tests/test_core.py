import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sudoku_ns import encoding as E, generator as G
from sudoku_ns.csp import CSPSolver
from sudoku_ns.neurosym import NeuroSymbolicSolver
from sudoku_ns.sat import CDCLSolver



def test_cdcl_basic():
    s = CDCLSolver(3)
    s.add_clause([1, 2]); s.add_clause([-1, 3]); s.add_clause([-2, 3]); s.add_clause([-3])
    assert s.solve() is False
    s = CDCLSolver(3)
    s.add_clause([1, 2]); s.add_clause([-1, 3])
    assert s.solve() is True


def test_assumption_core():
    s = CDCLSolver(3)
    s.add_clause([-1, -2])
    assert s.solve([1, 2, 3]) is False
    assert set(abs(l) for l in s.core) == {1, 2}
    assert s.solve([1, 3]) is True


def test_generated_puzzles_unique_and_solved():
    rng = random.Random(5)
    for _ in range(5):
        p, sol = G.random_puzzle(rng)
        assert CSPSolver().count(p, 2) == 1
        got, uniq, _ = E.solve_grid(p, check_unique=True)
        assert got == sol and uniq and E.is_valid_solution(got)


def test_solution_respects_diagonals():
    rng = random.Random(11)
    for _ in range(5):
        p, sol = G.random_puzzle(rng)
        assert sorted(sol[9 * i + i] for i in range(9)) == list(range(1, 10))
        assert sorted(sol[9 * i + 8 - i] for i in range(9)) == list(range(1, 10))


def test_standard_grid_with_repeated_diagonal_is_rejected():
    g = [((3 * (r % 3) + r // 3 + c) % 9) + 1 for r in range(9) for c in range(9)]
    diag = [g[10 * i] for i in range(9)]
    assert len(set(diag)) < 9          # valid standard Sudoku, bad diagonal
    assert not E.is_valid_solution(g)


def test_diagonal_conflict_is_unsat():
    p = [0] * 81
    p[0] = p[80] = 5                    # same digit twice on the main diagonal
    assert E.solve_grid(p)[0] is None


def test_unsat_puzzle():
    p = [0] * 81
    p[0] = p[1] = 5
    assert E.solve_grid(p)[0] is None


def test_hints_with_wrong_prediction_are_repaired():
    from sudoku_ns.neurosym import _solve_core
    rng = random.Random(9)
    p, sol = G.random_puzzle(rng, 28)
    P = np.full((81, 9), 0.01)
    blanks = [i for i in range(81) if not p[i]]
    for i in blanks:
        P[i, sol[i] - 1] = 0.95
    wrong = blanks[0]                          # confidently wrong prediction for one cell
    P[wrong, :] = 0.01
    P[wrong, sol[wrong] % 9] = 0.99
    r = _solve_core(p, P, "hints", 0.9, True)
    assert r.solution == sol and r.unique
    assert r.hints_dropped >= 1 or r.rounds >= 1


def test_guided_and_plain_agree():
    from sudoku_ns.neurosym import _solve_core
    p, sol = G.random_puzzle(random.Random(4), 26)
    P = np.random.default_rng(0).random((81, 9)) ** 3          # garbage "network"
    for mode in ("plain", "guided", "hints", "both"):
        assert _solve_core(p, P, mode, 0.9, False).solution == sol


def test_parser_strict():
    good = "board = [\n" + "".join("    [" + ", ".join(["_"] * 9) + "],\n" for _ in range(9)) + "]"
    assert G.parse_board_list(good) == [0] * 81
    for bad in (good.replace("_", "0", 1), good.replace("_", ".", 1), "5" * 81, good.replace("[_", "[10", 1)):
        try:
            G.parse_board_list(bad)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


def test_symmetry_preserves_validity():
    rng = random.Random(2)
    p, sol = G.random_puzzle(rng)
    t = G.symmetry_transform(sol, rng)
    assert E.is_valid_solution(t)


def test_explain_shows_unsatisfied_condition():
    from sudoku_ns.explain import explain_run
    hard, sol = G.random_puzzle(random.Random(5), 0)        # real conflicts occur
    txt = explain_run(hard, sol)
    assert "UNSATISFIED CONDITION" in txt and "Conflict #1" in txt
    easy, sol2 = G.random_puzzle(random.Random(6), 36)      # solved by deduction -> what-if demo
    txt2 = explain_run(easy, sol2)
    assert "UNSATISFIED CONDITION" in txt2 and "What if" in txt2


def test_fol_grounding_equals_cnf_encoding():
    from sudoku_ns import fol
    canon = lambda cls: sorted(tuple(sorted(c)) for c in cls)
    assert canon(fol.ground_clauses()) == canon(E.base_clauses(True))


def test_dpll_and_sequential_encoding_agree_with_cdcl():
    p, sol = G.random_puzzle(random.Random(3), 0)
    assert E.solve_grid(p, learning=False, use_vsids=False, seed=0)[0] == sol
    clauses, n = E.sequential_clauses()
    s = CDCLSolver(n)
    for c in clauses:
        s.add_clause(c)
    assert s.solve(E.givens_to_assumptions(p)) and E.model_to_grid(s.model) == sol


def test_uniqueness_certificate_checks_and_rejects_bad_proof():
    from sudoku_ns import proof
    p, sol = G.random_puzzle(random.Random(5), 0)
    unsat, _, checked = proof.certify_unique(p, sol)
    assert unsat and checked
    assert not proof.RupChecker([[1, 2]]).check_proof([[1]])      # [1] does not follow


def test_diagnosis_finds_the_corrupted_clue():
    from sudoku_ns.diagnose import diagnose
    p, sol = G.random_puzzle(random.Random(8), 36)
    cell = next(i for i in range(81) if p[i])
    bad = list(p)
    bad[cell] = p[cell] % 9 + 1
    diags, conflicts, _ = diagnose(bad, max_size=1, how="unique")
    assert conflicts and any(d.cells == (cell,) for d in diags)
    assert all(set(c) & {cell} for c in conflicts)                # every conflict contains it


def test_gnn_is_digit_equivariant_and_respects_candidates():
    import torch
    from sudoku_ns import gnn
    torch.manual_seed(0)
    net = gnn.ConstraintGNN(8, 3).eval()
    p, _ = G.random_puzzle(random.Random(1), 30)
    perm = [0, 2, 3, 4, 5, 6, 7, 8, 9, 1]
    P1 = gnn.predict_batch(net, np.array([p]), True)[0]
    P2 = gnn.predict_batch(net, np.array([[perm[d] for d in p]]), True)[0]
    assert np.allclose(P2[:, [perm[d] - 1 for d in range(1, 10)]], P1, atol=1e-5)
    from sudoku_ns.neural import candidates
    assert P1[candidates(p) == 0].max() < 1e-6


def test_fuzzy_loss_is_zero_exactly_on_a_solution():
    import torch
    from sudoku_ns import gnn
    _, sol = G.random_puzzle(random.Random(1))
    units = torch.tensor([u for us in gnn.unit_lists(True).values() for u in us])
    good = torch.nn.functional.one_hot(torch.tensor(sol) - 1, 9).float()[None]
    uniform = torch.full((1, 81, 9), 1 / 9)
    for t in gnn.TNORMS:
        assert gnn.fuzzy_loss(good, units, t) < 1e-4
    for t in ("product", "godel"):
        assert gnn.fuzzy_loss(uniform, units, t) > 0.1
    # Lukasiewicz: the uniform "don't know" assignment already satisfies every clause
    assert gnn.fuzzy_loss(uniform, units, "lukasiewicz") < 1e-4
