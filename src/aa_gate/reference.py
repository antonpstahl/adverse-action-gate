"""Reg B's reference groups and the shortfall of each block (plan §3.5): its exact Shapley value in the log-odds gap
between the applicant and the reference group, with the blocks as players. A positive shortfall pushed the applicant
toward a decline. Method 1 weights its group by leaf proximity to the applicant (decision 61)."""

from math import factorial

import numpy as np
import pandas as pd

from aa_gate.model import logit, risk
from aa_gate.settings import APPROVAL_RATE, BAND, BLOCKS, MAX_REASONS, N_REF, SEED


def groups(model, X_train: pd.DataFrame, cut: float) -> dict[int, pd.DataFrame]:
    """Comment 9(b)(2)-5. Method 1: the approved applicants just inside the cutoff, whose total score was "at or
    slightly above the minimum passing score", weighted for each applicant by proximity(). Method 2: all applicants,
    weighted equally. N_REF rows of each, drawn once."""
    r = risk(model, X_train)
    near = X_train[(r >= np.quantile(r, APPROVAL_RATE - BAND)) & (r <= cut)]
    return {m: X.sample(n=min(N_REF, len(X)), random_state=SEED) for m, X in ((1, near), (2, X_train))}


def proximity(leaf: np.ndarray, ref: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Method 1's weights (decision 61; Sudjianto's advice of 7 Dec 2026): the leaf proximity of each reference row to
    the applicant, averaged over the trees, where sharing a leaf counts the inverse of the number of training rows in
    it (RF-GAP, Rhodes et al. 2023; the forest weights of Meinshausen 2006), normalized to sum to one over the group.
    `leaf` is the applicant's leaf in each tree, `ref` and `train` the leaves of the reference and training rows
    (model.leaves). The reference rows are training rows, so a leaf without training rows is shared by none."""
    p = ((ref == leaf) / np.maximum((train == leaf).sum(axis=0), 1)).mean(axis=1)
    return p / p.sum()


def shapley(model, x: pd.Series, ref: pd.DataFrame, w: np.ndarray | None = None, blocks: dict = BLOCKS) -> pd.Series:
    """Exact: the value of a coalition of blocks is the mean log-odds over the reference rows, weighted by `w` if
    given, with those blocks set to the applicant's values; all 2^n coalitions are scored in one call. The values add
    up to the applicant's log-odds minus the reference rows' (weighted) mean log-odds."""
    names = list(blocks)
    n = len(names)
    cols = [[ref.columns.get_loc(c) for c in blocks[b]] for b in names]
    base, xv = ref.to_numpy(dtype=float), x[ref.columns].to_numpy(dtype=float)
    rows = []
    for mask in range(2**n):
        z = base.copy()
        for i in range(n):
            if mask >> i & 1:
                z[:, cols[i]] = xv[cols[i]]
        rows.append(z)
    scores = logit(model, pd.DataFrame(np.vstack(rows), columns=ref.columns)).reshape(2**n, len(ref))
    v = np.average(scores, axis=1, weights=w)
    phi = np.zeros(n)
    for mask in range(2**n):
        size = bin(mask).count("1")
        for i in range(n):
            if not mask >> i & 1:
                phi[i] += factorial(size) * factorial(n - size - 1) / factorial(n) * (v[mask | 1 << i] - v[mask])
    return pd.Series(phi, index=names)


def reasons(phi: pd.Series) -> list[str]:
    """The principal reasons: blocks with a positive shortfall, largest first, at most MAX_REASONS."""
    return list(phi[phi > 0].sort_values(ascending=False).index[:MAX_REASONS])
