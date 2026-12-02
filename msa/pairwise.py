"""Needleman-Wunsch global alignment (linear gaps), for sequences and profiles.

One DP engine (`nw`) is shared by pairwise alignment and profile-profile
alignment: both are "align two lists of columns given a column-vs-column score
matrix and a per-column gap cost".
"""
from __future__ import annotations

import numpy as np

from .scoring import GAP, Scoring


def nw_matrix(M: np.ndarray, del_cost: np.ndarray, ins_cost: np.ndarray) -> np.ndarray:
    """Fill the DP table.

    H[i, j] = best score aligning the first i columns of A with the first j of B.
    M[i, j]      score of A column i against B column j
    del_cost[i]  score of A column i against a gap
    ins_cost[j]  score of B column j against a gap

    Each row is vectorised: the "come from the left" recurrence
    H[i, j] = max(cand[j], H[i, j-1] + ins[j]) is a running maximum of
    cand - cumsum(ins).
    """
    n, m = M.shape
    c = np.concatenate(([0.0], np.cumsum(ins_cost)))
    H = np.empty((n + 1, m + 1))
    H[0] = c
    cand = np.empty(m + 1)
    for i in range(1, n + 1):
        d = del_cost[i - 1]
        cand[0] = H[i - 1, 0] + d
        np.maximum(H[i - 1, :-1] + M[i - 1], H[i - 1, 1:] + d, out=cand[1:])
        H[i] = np.maximum.accumulate(cand - c) + c
    return H


def traceback(H, M, del_cost, ins_cost):
    """Path from the top-left to the bottom-right cell of a filled table.

    Returns a list of (i, j) column pairs, -1 = gap. Ties prefer the diagonal,
    then "up" (gap in B), then "left" (gap in A).
    """
    i, j = M.shape
    path = []
    while i > 0 or j > 0:
        h = H[i, j]
        if i > 0 and j > 0 and np.isclose(h, H[i - 1, j - 1] + M[i - 1, j - 1]):
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and np.isclose(h, H[i - 1, j] + del_cost[i - 1]):
            path.append((i - 1, -1)); i -= 1
        else:
            path.append((-1, j - 1)); j -= 1
    path.reverse()
    return path


def nw(M, del_cost, ins_cost):
    """Return (score, path); path is a list of (i, j) column pairs, -1 = gap."""
    H = nw_matrix(M, del_cost, ins_cost)
    return float(H[-1, -1]), traceback(H, M, del_cost, ins_cost)


def pair_dp(a: str, b: str, scoring: Scoring):
    """Everything needed to display a pairwise DP: (M, H, path)."""
    M = scoring.pair_matrix(a, b)
    ga, gb = np.full(len(a), scoring.gap), np.full(len(b), scoring.gap)
    H = nw_matrix(M, ga, gb)
    return M, H, traceback(H, M, ga, gb)


def align_pair(a: str, b: str, scoring: Scoring):
    """Optimal global alignment of two sequences -> (score, row_a, row_b)."""
    M = scoring.pair_matrix(a, b)
    score, path = nw(M, np.full(len(a), scoring.gap), np.full(len(b), scoring.gap))
    ra = "".join(a[i] if i >= 0 else GAP for i, _ in path)
    rb = "".join(b[j] if j >= 0 else GAP for _, j in path)
    return score, ra, rb


def forward_backward(a: str, b: str, scoring: Scoring):
    """F[i, j]: best score of a[:i] vs b[:j];  B[i, j]: best score of a[i:] vs b[j:].

    F + B is the best score of any alignment forced through cell (i, j);
    used by Carrillo-Lipman pruning.
    """
    M = scoring.pair_matrix(a, b)
    ga, gb = np.full(len(a), scoring.gap), np.full(len(b), scoring.gap)
    F = nw_matrix(M, ga, gb)
    B = nw_matrix(M[::-1, ::-1], ga, gb)[::-1, ::-1]
    return F, B


def profile_matrices(rows_a: list[str], rows_b: list[str], scoring: Scoring):
    """Column-vs-column scores and per-column gap costs for two alignments.

    M[i, j] = sum over all cross pairs of rows of score(A[r][i], B[s][j]).
    einsum (not the @ operator) is used on purpose: on some macOS builds the
    Accelerate BLAS behind matmul emits spurious floating-point warnings.
    """
    ca, cb = scoring.column_counts(rows_a), scoring.column_counts(rows_b)
    M = np.einsum("ib,jb->ij", np.einsum("ia,ab->ib", ca, scoring.E), cb)
    g = scoring.gap_index
    del_cost = scoring.gap * (len(rows_a) - ca[:, g]) * len(rows_b)
    ins_cost = scoring.gap * (len(rows_b) - cb[:, g]) * len(rows_a)
    return M, del_cost, ins_cost


def profile_dp(rows_a: list[str], rows_b: list[str], scoring: Scoring):
    """Everything needed to display a profile-profile DP: (M, H, path)."""
    M, del_cost, ins_cost = profile_matrices(rows_a, rows_b, scoring)
    H = nw_matrix(M, del_cost, ins_cost)
    return M, H, traceback(H, M, del_cost, ins_cost)


def align_profiles(rows_a: list[str], rows_b: list[str], scoring: Scoring):
    """Align two alignments, maximising the SP score between them.

    Column-vs-column score = sum of scores over all cross pairs of rows, so the
    result is the optimal way to merge the two blocks without changing either.
    Returns (cross_score, merged_rows) with rows_a first.
    """
    M, del_cost, ins_cost = profile_matrices(rows_a, rows_b, scoring)
    score, path = nw(M, del_cost, ins_cost)
    out_a = ["".join(r[i] if i >= 0 else GAP for i, _ in path) for r in rows_a]
    out_b = ["".join(r[j] if j >= 0 else GAP for _, j in path) for r in rows_b]
    return score, out_a + out_b


def all_pairs(seqs: list[str], scoring: Scoring):
    """All pairwise alignments.

    Returns (S, D, alns): S[i, j] optimal score, D[i, j] = 1 - fractional
    identity (a distance), alns[(i, j)] = (row_i, row_j) for i < j.
    """
    k = len(seqs)
    S, D, alns = np.zeros((k, k)), np.zeros((k, k)), {}
    for i in range(k):
        for j in range(i + 1, k):
            s, ra, rb = align_pair(seqs[i], seqs[j], scoring)
            same = sum(x == y and x != GAP for x, y in zip(ra.upper(), rb.upper()))
            S[i, j] = S[j, i] = s
            D[i, j] = D[j, i] = 1 - same / max(1, min(len(seqs[i]), len(seqs[j])))
            alns[(i, j)] = (ra, rb)
    return S, D, alns
