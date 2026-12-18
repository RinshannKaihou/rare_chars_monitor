"""Core scoring and streaming feature helpers for token-only rare_chars detection (rc2t / msprobe)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..vocab.tables import RareModel

WIN = 64
GB_GATE = 0.05
DEFAULT_GB_THRESHOLD = 3.85


def format_gb_reason(threshold: float = DEFAULT_GB_THRESHOLD) -> str:
    """Format the GBDT trigger rule name, matching msprobe's 'gb>3.85 & letter'."""
    if abs(threshold - round(threshold, 2)) < 1e-9:
        return f"gb>{threshold:.2f} & letter"
    return f"gb>{threshold:g} & letter"


class GBScorer:
    """Fast GBDT decision-function evaluator (QuickScorer with heap-walk fallback).

    Produces bit-for-bit identical float64 scores to `msprobe.response_anomaly._rare_chars._gb_score`
    while running ~4.5x faster on single-row online evaluations.
    """

    def __init__(self, model: RareModel) -> None:
        self.base: float = model.gb_base
        self.depth: int = model.gb_depth
        self.feat: np.ndarray = model.gb_feat
        self.thr: np.ndarray = model.gb_thr
        self.cat: np.ndarray = model.gb_cat
        self.mask: np.ndarray = model.gb_mask
        self.leaf: np.ndarray = model.gb_leaf
        self.cols: Optional[np.ndarray] = model.cols
        self._use_quick: bool = self._try_build_quickscorer()

    def _try_build_quickscorer(self) -> bool:
        ni = (1 << self.depth) - 1
        feat, thr, cat, cmask, nmask, tree, leafv, leaf0 = [], [], [], [], [], [], [], []
        for t in range(len(self.feat)):
            leaves = []

            def walk(k: int, d: int) -> int:
                if d == self.depth or (not self.cat[t, k] and np.isinf(self.thr[t, k])):
                    span = 1 << (self.depth - d)
                    leaves.append(self.leaf[t, (k + 1) * span - 1 - ni])
                    return 1 << (len(leaves) - 1)
                j = len(feat)
                feat.append(self.feat[t, k])
                thr.append(self.thr[t, k])
                cat.append(self.cat[t, k])
                cmask.append(self.mask[t, k])
                nmask.append(0)
                tree.append(t)
                left = walk(2 * k + 1, d + 1)
                right = walk(2 * k + 2, d + 1)
                nmask[j] = left
                return left | right

            walk(0, 0)
            if len(leaves) > 63:
                return False
            leaf0.append(len(leafv))
            leafv.extend(leaves)

        if not feat:
            return False

        self._qfeat = np.array(feat, dtype=np.int64)
        self._qthr = np.array(thr, dtype=np.float64)
        self._qcat = np.flatnonzero(cat)
        self._qcfeat = self._qfeat[self._qcat]
        self._qcmask = np.array(cmask, dtype=np.int64)[self._qcat]
        self._qrule = np.array([~np.int64(m) for m in nmask], dtype=np.int64)
        self._qfull = np.int64(-1)
        self._qstart = np.r_[0, np.flatnonzero(np.diff(np.array(tree, dtype=np.int64))) + 1].astype(np.int64)
        self._qleaf = np.array(leafv, dtype=np.float64)
        self._qleaf0 = np.array(leaf0, dtype=np.int64)
        codes = np.arange(32, dtype=np.int64)
        self._qclut = ((self._qcmask[:, None] >> codes[None, :]) & 1) == 0
        self._qcrow = np.arange(len(self._qcat), dtype=np.int64)
        return True

    def _heap_score(self, x_mat: np.ndarray) -> np.ndarray:
        n, num_trees, depth = len(x_mat), len(self.feat), self.depth
        node = np.zeros((n, num_trees), dtype=np.int64)
        rows, cols = np.arange(n)[:, None], np.arange(num_trees)
        for _ in range(depth):
            v = x_mat[rows, self.feat[cols, node]]
            go_r = ((self.mask[cols, node] >> np.clip(v, 0, 31).astype(np.int64)) & 1) == 0
            node = 2 * node + 1 + np.where(self.cat[cols, node], go_r, v > self.thr[cols, node])
        leaf_idx = node - ((1 << depth) - 1)
        return self.base + np.ascontiguousarray(self.leaf[cols, leaf_idx]).sum(1)

    def score_one(self, x_row: np.ndarray) -> float:
        """Score a single 1D feature vector of length 21."""
        x = x_row[self.cols] if self.cols is not None else x_row
        if not self._use_quick:
            return float(self._heap_score(x[None, :])[0])
        right = x[self._qfeat] > self._qthr
        if len(self._qcat):
            right[self._qcat] = self._qclut[self._qcrow, np.clip(x[self._qcfeat], 0, 31).astype(np.int64)]
        m = np.bitwise_and.reduceat(np.where(right, self._qrule, self._qfull), self._qstart)
        low = m & -m
        return float(self.base + self._qleaf[self._qleaf0 + np.frexp(low.astype(np.float64))[1] - 1].sum())

    def score(self, x_mat: np.ndarray) -> np.ndarray:
        """Score a 2D float64 feature matrix `[n, 21]` -> float64 `[n]`."""
        n = len(x_mat)
        if not n:
            return np.zeros(0, dtype=np.float64)
        if n == 1:
            return np.array([self.score_one(x_mat[0])], dtype=np.float64)
        if self.cols is not None:
            x_mat = x_mat[:, self.cols]
        if not self._use_quick:
            return self._heap_score(x_mat)
        xt = np.ascontiguousarray(x_mat.T)
        right = xt.take(self._qfeat, 0) > self._qthr[:, None]
        if len(self._qcat):
            c = np.clip(xt.take(self._qcfeat, 0), 0, 31).astype(np.int64)
            right[self._qcat] = ((self._qcmask[:, None] >> c) & 1) == 0
        m = np.bitwise_and.reduceat(np.where(right, self._qrule[:, None], self._qfull), self._qstart, axis=0)
        low = m & -m
        idx = np.frexp(low.astype(np.float64))[1] - 1
        leaves = np.ascontiguousarray(self._qleaf[self._qleaf0[:, None] + idx].T)
        return self.base + leaves.sum(1)


def share_stream(
    cls: np.ndarray,
    isl: np.ndarray,
    counts: np.ndarray,
    letters: int,
) -> Tuple[np.ndarray, int]:
    """Streaming cumulative same-script letter share `fs`; updates `counts` in place."""
    n = len(cls)
    fs = np.ones(n, dtype=np.float64)
    li = np.flatnonzero(isl)
    n_let = len(li)
    if n_let:
        lc = cls[li]
        c0 = int(lc[0])
        if (lc == c0).all():
            k = np.arange(1, n_let + 1, dtype=np.int64)
            fs[li] = (counts[c0] + k) / (letters + k)
            counts[c0] += n_let
        else:
            tot = letters + np.arange(1, n_let + 1, dtype=np.int64)
            for c in np.unique(lc).tolist():
                m = lc == c
                cm = np.cumsum(m)
                fs[li[m]] = (counts[c] + cm[m]) / tot[m]
                counts[c] += int(cm[-1])
        letters += n_let
    return fs, letters


def window_share_chunk(
    cls: np.ndarray,
    isl: np.ndarray,
    idx: np.ndarray,
    hist: np.ndarray,
) -> np.ndarray:
    """Compute smoothed local window share `fsw` over the preceding <= WIN letter classes at `idx`."""
    n_idx = len(idx)
    if not n_idx:
        return np.ones(0, dtype=np.float64)
    if n_idx == 1:
        i = int(idx[0])
        if not isl[i]:
            return np.ones(1, dtype=np.float64)
        lc = cls[isl]
        nb = int(isl[:i].sum())
        n_hist = len(hist)
        j = n_hist + nb
        lo = max(j - WIN, 0)
        c = int(cls[i])
        cnt = int((hist[lo:] == c).sum()) + int((lc[max(lo - n_hist, 0) : nb] == c).sum())
        return np.array([(cnt + 1) / (j - lo + 1)], dtype=np.float64)

    out = np.ones(n_idx, dtype=np.float64)
    letter_mask = isl[idx]
    if letter_mask.any():
        lc = cls[isl]
        seq = np.concatenate((hist, lc)) if len(hist) else lc
        j = (len(hist) + np.cumsum(isl) - isl)[idx]
        lo = np.maximum(j - WIN, 0)
        c = cls[idx]
        for cc in np.unique(c[letter_mask]).tolist():
            cum = np.r_[0, np.cumsum(seq == cc)]
            sel = letter_mask & (c == cc)
            out[sel] = (cum[j[sel]] - cum[lo[sel]] + 1) / (j[sel] - lo[sel] + 1)
    return out
