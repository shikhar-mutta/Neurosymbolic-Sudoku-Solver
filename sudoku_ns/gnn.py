"""Constraint-graph neural network (the neural module).

The network works on the same structure as the logic: one node per proposition x[cell, digit].
Messages flow between propositions that share a clause (same digit in a row / column / box /
diagonal, or different digits in the same cell).  All weights are shared over cells and digits,
so relabelling the digits permutes the output in the same way (digit equivariance), and the same
weights run on classic and diagonal rules (only the adjacency matrices change).

Training loss: cross-entropy against the solution and/or a *fuzzy-logic loss*: every CNF clause of
the rules is evaluated with a fuzzy t-norm / t-conorm on the predicted probabilities and its
falsity is penalised.  The fuzzy loss needs no solutions at all.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config

TNORMS = ("product", "lukasiewicz", "godel")


def unit_lists(diagonal: bool) -> dict[str, list[list[int]]]:
    rows = [[9 * r + c for c in range(9)] for r in range(9)]
    cols = [[9 * r + c for r in range(9)] for c in range(9)]
    boxes = [[9 * (3 * br + i) + 3 * bc + j for i in range(3) for j in range(3)]
             for br in range(3) for bc in range(3)]
    diags = [[10 * i for i in range(9)], [8 * i + 8 for i in range(9)]] if diagonal else []
    return {"row": rows, "col": cols, "box": boxes, "diag": diags}


def adjacency(diagonal: bool) -> torch.Tensor:
    """(4, 81, 81): peers by unit type, scaled by 1/8."""
    A = torch.zeros(4, 81, 81)
    for t, units in enumerate(unit_lists(diagonal).values()):
        for u in units:
            for i in u:
                for j in u:
                    if i != j:
                        A[t, i, j] = 1 / 8
    return A


def candidate_mask(grids: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Symbolic elimination: (B,81,9) mask of digits not already used by a peer."""
    oh = F.one_hot(grids, 10)[..., 1:].float()                     # (B,81,9)
    used = torch.matmul((A.sum(0) > 0).float(), oh) > 0
    return torch.where(grids[..., None] > 0, oh.bool(), ~used)


def fuzzy_loss(p: torch.Tensor, units: torch.Tensor, tnorm: str = "product") -> torch.Tensor:
    """Mean falsity of the rule clauses under fuzzy semantics.  p: (B,81,9), units: (U,9).

    clause 'digit d appears in unit u'      = OR_i p_i
    clause 'not both at cells i and j'      = NOT p_i OR NOT p_j
    clause 'cell holds at most/at least one' is enforced by the softmax itself."""
    q = p[:, units]                                                # (B,U,9 cells,9 digits)
    i, j = torch.triu_indices(9, 9, 1)
    a, b = q[:, :, i], q[:, :, j]                                  # (B,U,36,9)
    eps = 1e-6
    if tnorm == "product":          # S(a,b)=a+b-ab ; semantic loss = -log truth
        some = 1 - torch.prod(1 - q.clamp(max=1 - eps), dim=2)
        return -torch.log(some.clamp(min=eps)).mean() - 8 * torch.log((1 - a * b).clamp(min=eps)).mean()
    if tnorm == "lukasiewicz":      # S(a,b)=min(1,a+b)
        some = q.sum(2).clamp(max=1)
        return (1 - some).mean() + 8 * (a + b - 1).clamp(min=0).mean()
    if tnorm == "godel":            # Zadeh max / min
        return (1 - q.amax(2)).mean() + 8 * torch.minimum(a, b).mean()
    raise ValueError(tnorm)


class ConstraintGNN(nn.Module):
    def __init__(self, hidden: int = 32, steps: int = 12):
        super().__init__()
        self.hidden, self.steps = hidden, steps
        self.embed = nn.Linear(3, hidden)
        self.update = nn.Sequential(nn.Linear(6 * hidden + 3, 2 * hidden), nn.ReLU(),
                                    nn.Linear(2 * hidden, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, grids: torch.Tensor, A: torch.Tensor, steps: int | None = None):
        """Return the list of masked logits (B,81,9), one per message-passing step."""
        B = grids.shape[0]
        mask = candidate_mask(grids, A)
        given = F.one_hot(grids, 10)[..., 1:].float()
        filled = (grids > 0).float()[..., None].expand(-1, -1, 9)
        x = torch.stack([given, filled, mask.float()], -1)         # (B,81,9,3)
        h = self.embed(x)
        outs = []
        for _ in range(steps or self.steps):
            flat = h.reshape(B, 81, -1)
            msgs = [torch.matmul(A[t], flat).reshape_as(h) for t in range(4)]
            cell = h.mean(2, keepdim=True).expand_as(h)
            h = self.norm(h + self.update(torch.cat([h, *msgs, cell, x], -1)))
            outs.append(self.out(h).squeeze(-1).masked_fill(~mask, -1e4))
        return outs


def train_model(puzzles: np.ndarray, solutions: np.ndarray, *, hidden=32, steps=12, loss="hybrid",
                tnorm="product", lam=0.1, iters=2000, batch=32, lr=3e-3, seed=0, diagonal=True,
                log=None) -> ConstraintGNN:
    """loss: 'ce' (supervised), 'fuzzy' (no labels), 'hybrid' (ce + lam * fuzzy)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ConstraintGNN(hidden, steps)
    A = adjacency(diagonal)
    units = torch.tensor([u for us in unit_lists(diagonal).values() for u in us])
    X, Y = torch.from_numpy(puzzles).long(), torch.from_numpy(solutions).long() - 1
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters, pct_start=0.1)
    t0 = time.time()
    for it in range(1, iters + 1):
        idx = torch.from_numpy(rng.integers(0, len(X), batch))
        x = X[idx]
        outs = net(x, A)
        blank = x == 0
        total, weight = 0.0, 0.0
        for k, logits in enumerate(outs):                          # deep supervision
            w = (k + 1) / len(outs)
            term = 0.0
            if loss in ("ce", "hybrid"):
                term = F.cross_entropy(logits[blank], Y[idx][blank])
            if loss in ("fuzzy", "hybrid") and (loss == "fuzzy" or k == len(outs) - 1):
                f = fuzzy_loss(logits.softmax(-1), units, tnorm)
                term = term + (f if loss == "fuzzy" else lam * f)
            total, weight = total + w * term, weight + w
        total = total / weight
        opt.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if log and (it % max(1, iters // 10) == 0):
            log(f"iter {it}/{iters} loss {total.item():.4f} ({time.time() - t0:.0f}s)")
    return net.eval()


@torch.no_grad()
def predict_batch(net: ConstraintGNN, grids: np.ndarray, diagonal: bool, steps: int | None = None,
                  chunk: int = 128) -> np.ndarray:
    A = adjacency(diagonal)
    g = torch.from_numpy(np.asarray(grids)).long()
    return np.concatenate([net(g[i:i + chunk], A, steps)[-1].softmax(-1).numpy()
                           for i in range(0, len(g), chunk)])


def save(net: ConstraintGNN, path, **meta):
    torch.save({"state": net.state_dict(), "hidden": net.hidden, "steps": net.steps, "meta": meta}, path)


def load(path) -> ConstraintGNN:
    d = torch.load(path, weights_only=True)
    net = ConstraintGNN(d["hidden"], d["steps"])
    net.load_state_dict(d["state"])
    return net.eval()


class GNNGuide:
    """Same interface as ``neural.NeuralGuide``: predict(grid) -> (81, 9) probabilities."""

    def __init__(self, net: ConstraintGNN, steps: int | None = None):
        self.net, self.steps = net, steps

    @classmethod
    def load(cls, path, steps=None):
        return cls(load(path), steps)

    def predict(self, grid) -> np.ndarray:
        return predict_batch(self.net, np.array([grid]), config.DIAGONAL, self.steps)[0]
