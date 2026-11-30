"""Reproduces all test-set numbers and figures of the report (parameters come from tune.py).

  python experiments/run_experiments.py            # everything -> results/results.json
  python experiments/run_experiments.py modes ...  # only the named sections
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from sudoku_ns import encoding as E, generator as G, gnn, proof
from sudoku_ns.csp import CSPSolver
from sudoku_ns.diagnose import RANKINGS, Diagnoser, neural_scores, rank
from sudoku_ns.neural import NeuralGuide
from sudoku_ns.neurosym import _solve_core
from sudoku_ns.sat import CDCLSolver

RES = ROOT / "results" / "results.json"
BEST = json.load(open(ROOT / "results" / "tune_solver.json"))["best"]
D = np.load(ROOT / "data" / "puzzles.npz")
CLUES = (D["test_x"] > 0).sum(1)


def subset(lo, hi, limit=None):
    idx = np.where((CLUES >= lo) & (CLUES <= hi))[0][:limit]
    return [([int(v) for v in D["test_x"][i]], [int(v) for v in D["test_y"][i]]) for i in idx]


MINIMAL, MEDIUM = subset(0, 24), subset(28, 32)


def gnn_guide():
    return gnn.GNNGuide.load(ROOT / "models" / "gnn.pt", BEST["steps"])


def mlp_guide():
    return NeuralGuide.load(ROOT / "models" / "guide.pkl")


def quality(P, puzzles):
    x = np.array([p for p, _ in puzzles])
    y = np.array([s for _, s in puzzles])
    pred, conf, blank = P.argmax(-1) + 1, P.max(-1), x == 0
    ok = (pred == y)
    out = dict(blank_acc=float(ok[blank].mean()), solved=float((ok | ~blank).all(1).mean()))
    for t in (0.9, BEST["tau"]):
        sel = blank & (conf >= t)
        out[f"precision@{t}"] = float(ok[sel].mean()) if sel.any() else None
        out[f"coverage@{t}"] = float(sel.sum() / blank.sum())
    return out


def sec_neural():
    net = gnn.load(ROOT / "models" / "gnn.pt")
    mlp = mlp_guide()
    out = {}
    for name, ps in [("minimal", MINIMAL), ("medium", MEDIUM)]:
        x = np.array([p for p, _ in ps])
        out[name] = dict(n=len(ps),
                         mlp=quality(np.stack([mlp.predict(p) for p, _ in ps]), ps),
                         gnn=quality(gnn.predict_batch(net, x, True, BEST["steps"]), ps))
        out[name]["gnn_by_steps"] = {T: quality(gnn.predict_batch(net, x, True, T), ps)
                                     for T in (2, 4, 6, 8, 12, 18, 24, 32, 48)}
    out["mlp_params"] = int(sum(w.size for w in mlp.model.coefs_) + sum(b.size for b in mlp.model.intercepts_))
    out["gnn_params"] = int(sum(p.numel() for p in net.parameters()))
    # transfer to classic rules (never seen in training): same weights, diagonal adjacency removed
    code = ("import sys,json;sys.path[:0]=['.','experiments'];from make_data import one;"
            "print(json.dumps([one(30_000_000+i) for i in range(300)]))")
    std = json.loads(subprocess.check_output([sys.executable, "-c", code], cwd=ROOT,
                                             env={**os.environ, "SUDOKU_VARIANT": "standard"}))
    x = np.array([p for p, _ in std])
    out["transfer_standard"] = quality(gnn.predict_batch(net, x, False, BEST["steps"]), std)
    return out


def paired(a, b, n_boot=4000):
    """Mean reduction a - b with a 95% bootstrap interval and Wilcoxon signed-rank p-value."""
    d = np.array(a, float) - np.array(b, float)
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)


def sec_modes():
    guides = {"mlp": mlp_guide(), "gnn": gnn_guide()}
    grids = [p for p, _ in MINIMAL]
    out, per = {"n": len(grids)}, {}
    Ps, net_ms = {}, {}
    for g, guide in guides.items():
        guide.predict(grids[0])
        t = time.time()
        Ps[g] = [guide.predict(p) for p in grids]
        net_ms[g] = 1000 * (time.time() - t) / len(grids)
    runs = [("plain", None, "plain")] + [(f"{g}:{m}", g, m) for g in guides for m in ("guided", "hints", "both")]
    for name, g, mode in runs:
        rs = [_solve_core(p, Ps[g][k] if g else None, mode, BEST["tau"], False, BEST["scale"],
                          var_decay=BEST["var_decay"], restart_base=BEST["restart_base"])
              for k, p in enumerate(grids)]
        conf = [r.conflicts for r in rs]
        per[name] = conf
        out[name] = dict(correct=float(np.mean([r.solution == s for r, (_, s) in zip(rs, MINIMAL)])),
                         decisions=float(np.mean([r.decisions for r in rs])),
                         conflicts=float(np.mean(conf)), conflicts_p95=float(np.percentile(conf, 95)),
                         conflicts_max=int(max(conf)), zero_conflict=float(np.mean([c == 0 for c in conf])),
                         hints=float(np.mean([r.hints_used for r in rs])),
                         dropped=float(np.mean([r.hints_dropped for r in rs])),
                         solver_ms=float(1000 * np.mean([r.time for r in rs])),
                         net_ms=net_ms[g] if g else 0.0)
    out["paired_conflicts_vs_plain"] = {k: paired(per["plain"], v) for k, v in per.items() if k != "plain"}
    hard = np.argsort(per["plain"])[::-1][:50]
    out["hardest50"] = {k: float(np.mean(np.array(v)[hard])) for k, v in per.items()}
    return out


def run_cdcl(clauses, n_vars, assumptions, **kw):
    t = time.time()
    s = CDCLSolver(n_vars, **kw)
    for c in clauses:
        s.add_clause(c)
    ok = s.solve(assumptions, max_conflicts=50_000)
    return ok, s, time.time() - t


def sec_solver():
    grids = [p for p, _ in MINIMAL[:150]]
    tuned = dict(var_decay=BEST["var_decay"], restart_base=BEST["restart_base"])
    enc = {"extended (pairwise)": (E.base_clauses(True), 729), "minimal (pairwise)": (E.base_clauses(False), 729),
           "sequential counter": E.sequential_clauses()}
    configs = [("CDCL (tuned)", "extended (pairwise)", tuned),
               ("CDCL, no VSIDS", "extended (pairwise)", dict(tuned, use_vsids=False, seed=0)),
               ("CDCL, no restarts", "extended (pairwise)", dict(tuned, use_restarts=False)),
               ("DPLL (no learning)", "extended (pairwise)", dict(learning=False, use_vsids=False, seed=0)),
               ("CDCL, minimal encoding", "minimal (pairwise)", tuned),
               ("CDCL, sequential counter", "sequential counter", tuned)]
    out = {"n": len(grids), "encodings": {k: dict(vars=n, clauses=len(c)) for k, (c, n) in enc.items()},
           "configs": {}}
    for name, e, kw in configs:
        cl, n = enc[e]
        rs = [run_cdcl(cl, n, E.givens_to_assumptions(g), **kw) for g in grids]
        out["configs"][name] = dict(conflicts=float(np.mean([s.stats.conflicts for _, s, _ in rs])),
                                    decisions=float(np.mean([s.stats.decisions for _, s, _ in rs])),
                                    ms=float(1000 * np.mean([t for *_, t in rs])),
                                    unfinished=sum(ok is None for ok, *_ in rs))
        print(name, out["configs"][name], flush=True)

    t = time.time()
    nodes = []
    for g in grids:
        c = CSPSolver()
        c.solve(g)
        nodes.append(c.nodes)
    out["external"] = {"CSP backtracking (MRV)": dict(ms=1000 * (time.time() - t) / len(grids),
                                                      nodes=float(np.mean(nodes)))}
    from pysat.solvers import Solver
    import z3
    for name in ("minisat22", "glucose4"):
        t = time.time()
        for g in grids:
            with Solver(name=name, bootstrap_with=enc["extended (pairwise)"][0]) as s:
                assert s.solve(E.givens_to_assumptions(g))
        out["external"][name + " (PySAT)"] = dict(ms=1000 * (time.time() - t) / len(grids))
    units = [[9 * r + c for r, c in u] for u in E._units()]
    t = time.time()
    for g, (_, sol) in zip(grids, MINIMAL):
        s = z3.Solver()
        x = [z3.Int(f"x{i}") for i in range(81)]
        s.add([z3.And(v >= 1, v <= 9) for v in x])
        s.add([z3.Distinct([x[i] for i in u]) for u in units])
        s.add([x[i] == d for i, d in enumerate(g) if d])
        assert s.check() == z3.sat and [s.model()[v].as_long() for v in x] == sol
    out["external"]["Z3, SMT integers + Distinct"] = dict(ms=1000 * (time.time() - t) / len(grids))

    lens, ok, t = [], 0, time.time()
    for g, sol in MINIMAL[:100]:
        unsat, n, checked = proof.certify_unique(g, sol)
        ok += unsat and checked
        lens.append(n)
    out["certificates"] = dict(n=100, verified=int(ok), mean_learned=float(np.mean(lens)),
                               max_learned=int(max(lens)), ms=1000 * (time.time() - t) / 100)
    return out


def corrupt(puzzle, k, rng):
    """Change k givens to a digit that does not visibly clash with any other given."""
    from sudoku_ns.csp import CELL_UNITS, UNITS
    bad = list(puzzle)
    cells = rng.sample([i for i in range(81) if puzzle[i]], k)
    for i in cells:
        peers = {j for u in CELL_UNITS[i] for j in UNITS[u] if j != i}
        options = [d for d in range(1, 10) if d != puzzle[i] and all(bad[j] != d for j in peers)]
        if not options:
            return corrupt(puzzle, k, rng)
        bad[i] = rng.choice(options)
    return bad, tuple(sorted(cells))


def sec_diagnosis(n=80):
    guides = {"gnn": gnn_guide(), "mlp": mlp_guide()}
    out = {}
    for clues_name, ps in [("30 clues", subset(29, 31, n)), ("36 clues", subset(35, 37, n))]:
        for k in (1, 2):
            rng = random.Random(1000 + k)
            tie = np.random.default_rng(5)
            hit1, hit3 = {}, {}
            recovered = used = undetectable = found_all = 0
            n_diag, n_conf, calls, secs = [], [], [], []
            for puzzle, sol in ps:
                bad, truth = corrupt(puzzle, k, rng)
                t = time.time()
                dz = Diagnoser(bad)
                cells, conflicts = dz.diagnoses(max_size=2)
                if cells == [()]:                       # still consistent: the error is invisible
                    undetectable += 1
                    continue
                diags = [dz.examine(c) for c in cells]
                used += 1
                found_all += any(d.cells == truth for d in diags)
                n_diag.append(len(diags))
                n_conf.append(len(conflicts))
                calls.append(dz.calls)
                for g, guide in guides.items():
                    neural_scores(bad, diags, guide)
                    for how in RANKINGS:
                        if g == "mlp" and how in ("cardinality", "unique"):
                            continue
                        key = how if how in ("cardinality", "unique") else f"{how} ({g})"
                        order = rank(diags, how, tie)
                        hit1[key] = hit1.get(key, 0) + (order[0].cells == truth)
                        hit3[key] = hit3.get(key, 0) + any(d.cells == truth for d in order[:3])
                        if key == "full (gnn)":
                            recovered += order[0].solution == sol
                secs.append(time.time() - t)
            out[f"{clues_name}, {k} wrong"] = dict(
                n=used, undetectable=undetectable, truth_among_diagnoses=found_all / used,
                top1={h: v / used for h, v in hit1.items()}, top3={h: v / used for h, v in hit3.items()},
                recovered=recovered / used, diagnoses=float(np.mean(n_diag)), conflict_sets=float(np.mean(n_conf)),
                sat_calls=float(np.mean(calls)), seconds=float(np.mean(secs)))
            print(clues_name, k, out[f"{clues_name}, {k} wrong"], flush=True)
    return out


def figures(R):
    fig_dir = ROOT / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
    for name, mark in [("medium", "o-"), ("minimal", "s-")]:
        by = R["neural"][name]["gnn_by_steps"]
        T = [int(t) for t in by]
        label = {"minimal": "hard", "medium": "medium"}[name]
        ax[0].plot(T, [100 * by[t]["blank_acc"] for t in by], mark, label=f"{label}: blank cells")
        ax[1].plot(T, [100 * by[t]["solved"] for t in by], mark, label=f"{label}: whole grid")
    for a, lab in zip(ax, ("blank-cell accuracy (%)", "grids solved by the network alone (%)")):
        a.set_xlabel("message-passing steps T at inference")
        a.set_ylabel(lab, fontsize=8)
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(fig_dir / "gnn_steps.pdf")
    plt.close()


if __name__ == "__main__":
    sections = {"neural": sec_neural, "modes": sec_modes, "solver": sec_solver, "diagnosis": sec_diagnosis}
    R = json.load(open(RES)) if RES.exists() else {}
    R = {k: v for k, v in R.items() if k in sections}
    R["best"] = BEST
    for name in sys.argv[1:] or sections:
        t = time.time()
        R[name] = json.loads(json.dumps(sections[name]()))
        json.dump(R, open(RES, "w"), indent=1)
        print(f"== {name} done in {time.time() - t:.0f}s", flush=True)
        print(json.dumps(R[name], indent=1), flush=True)
    if "neural" in R:
        figures(R)
