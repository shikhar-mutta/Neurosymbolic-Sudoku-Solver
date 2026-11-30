"""Parameter search.  All choices are made on the validation split only.

  python experiments/tune.py neural    # network width / depth / loss / t-norm / lambda
  python experiments/tune.py final     # retrain the best setting for longer -> models/gnn.pt
  python experiments/tune.py solver    # CDCL parameters, hint threshold, guidance scale
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from sudoku_ns import gnn

RES = ROOT / "results"
BASE = dict(hidden=24, steps=12, loss="hybrid", tnorm="product", lam=0.1, lr=3e-3, iters=1000, batch=32)
VARIANTS = {
    "base (h24 T12 hybrid product 0.1)": {},
    "hidden 16": dict(hidden=16),
    "hidden 32": dict(hidden=32),
    "steps 6": dict(steps=6),
    "steps 18": dict(steps=18),
    "lr 1e-3": dict(lr=1e-3),
    "lr 8e-3": dict(lr=8e-3),
    "loss CE only": dict(loss="ce"),
    "hybrid lambda 0.01": dict(lam=0.01),
    "hybrid lambda 1.0": dict(lam=1.0),
    "fuzzy only, product": dict(loss="fuzzy"),
    "fuzzy only, Lukasiewicz": dict(loss="fuzzy", tnorm="lukasiewicz"),
    "fuzzy only, Godel": dict(loss="fuzzy", tnorm="godel"),
}


def data():
    return np.load(ROOT / "data" / "puzzles.npz")


def evaluate(net, x, y, steps=None):
    P = gnn.predict_batch(net, x, True, steps)
    pred = P.argmax(-1) + 1
    blank = x == 0
    return dict(blank_acc=float((pred == y)[blank].mean()),
                solved=float(((pred == y) | ~blank).all(1).mean()))


def run(item):
    name, change = item
    torch.set_num_threads(2)
    d = data()
    cfg = {**BASE, **change}
    t = time.time()
    net = gnn.train_model(d["train_x"], d["train_y"], **cfg)
    out = dict(cfg=cfg, train_s=time.time() - t, params=sum(p.numel() for p in net.parameters()),
               **evaluate(net, d["val_x"], d["val_y"]))
    print(f"{name:36s} acc {out['blank_acc']:.3f} solved {out['solved']:.3f} {out['train_s']:.0f}s", flush=True)
    return name, out


def neural():
    with get_context("spawn").Pool(4) as pool:
        res = dict(pool.map(run, list(VARIANTS.items()), chunksize=1))
    json.dump(res, open(RES / "tune_neural.json", "w"), indent=1)


def final(iters=6000):
    """Combine the best value of each searched factor (validation accuracy), then train longer."""
    res = json.load(open(RES / "tune_neural.json"))
    base = res["base (h24 T12 hybrid product 0.1)"]
    best = dict(BASE)
    for key, names in [("hidden", ["hidden 16", "hidden 32"]), ("steps", ["steps 6", "steps 18"]),
                       ("lr", ["lr 1e-3", "lr 8e-3"]),
                       ("lam", ["loss CE only", "hybrid lambda 0.01", "hybrid lambda 1.0"])]:
        top = max([base] + [res[n] for n in names], key=lambda r: r["blank_acc"])
        best[key] = top["cfg"][key]
        if key == "lam":
            best["loss"] = top["cfg"]["loss"]
    best["iters"] = iters
    print("final configuration", best, flush=True)
    torch.set_num_threads(8)
    d = data()
    t = time.time()
    net = gnn.train_model(d["train_x"], d["train_y"], log=lambda s: print(s, flush=True), **best)
    (ROOT / "models").mkdir(exist_ok=True)
    gnn.save(net, ROOT / "models" / "gnn.pt", **best)
    steps = {str(T): evaluate(net, d["val_x"], d["val_y"], T) for T in (6, 12, 18, 24, 32, 48)}
    out = dict(cfg=best, train_s=time.time() - t, params=sum(p.numel() for p in net.parameters()),
               val=evaluate(net, d["val_x"], d["val_y"]), inference_steps=steps)
    print(json.dumps(out, indent=1))
    json.dump(out, open(RES / "tune_final.json", "w"), indent=1)


def solver():
    from sudoku_ns import encoding as E
    from sudoku_ns.neurosym import _solve_core
    d = data()
    x, y = d["val_x"], d["val_y"]
    hard = [i for i in range(len(x)) if (x[i] > 0).sum() <= 24]
    grids = [[int(v) for v in x[i]] for i in hard]
    sols = [[int(v) for v in y[i]] for i in hard]
    steps_res = json.load(open(RES / "tune_final.json"))["inference_steps"]
    steps = int(min(steps_res, key=lambda T: (-round(steps_res[T]["blank_acc"], 3), int(T))))
    net = gnn.load(ROOT / "models" / "gnn.pt")
    Ps = gnn.predict_batch(net, np.array(grids), True, steps)
    out = {"n_puzzles": len(hard), "inference_steps": steps}

    def score(mode, tau=0.9, scale=1.0, **kw):
        rs = [_solve_core(g, P, mode, tau, False, scale, **kw) for g, P in zip(grids, Ps)]
        assert all(r.solution == s for r, s in zip(rs, sols))
        return dict(decisions=float(np.mean([r.decisions for r in rs])),
                    conflicts=float(np.mean([r.conflicts for r in rs])),
                    dropped=float(np.mean([r.hints_dropped for r in rs])),
                    ms=float(1000 * np.mean([r.time for r in rs])))

    out["var_decay"] = {str(v): score("plain", var_decay=v) for v in (0.8, 0.9, 0.95, 0.99)}
    out["restart_base"] = {str(v): score("plain", restart_base=v) for v in (8, 16, 64, 256)}
    out["tau"] = {str(t): score("hints", tau=t) for t in (0.5, 0.7, 0.9, 0.99, 0.999)}
    out["scale"] = {str(s): score("guided", scale=s) for s in (0.1, 1.0, 10.0, 100.0)}
    for key in ("var_decay", "restart_base", "tau", "scale"):
        print(key, {k: (round(v["conflicts"], 2), round(v["decisions"], 2)) for k, v in out[key].items()})
    pick = lambda key: float(min(out[key], key=lambda k: (out[key][k]["conflicts"], out[key][k]["decisions"])))
    out["best"] = dict(var_decay=pick("var_decay"), restart_base=int(pick("restart_base")),
                       tau=pick("tau"), scale=pick("scale"), steps=steps)
    print("best", out["best"])
    json.dump(out, open(RES / "tune_solver.json", "w"), indent=1)


if __name__ == "__main__":
    {"neural": neural, "final": final, "solver": solver}[sys.argv[1]]()
