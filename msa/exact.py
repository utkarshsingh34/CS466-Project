"""Exact SP-optimal MSA: full multidimensional DP and Carrillo-Lipman pruning."""
from __future__ import annotations

import heapq
import itertools
import math

from .heuristics import center_star, progressive
from .pairwise import forward_backward
from .scoring import GAP, Scoring


class TooLarge(ValueError):
    """Raised when the exact search space exceeds the configured budget."""


def _moves(k: int, gap: float):
    """All 2^k - 1 column types. A move is the set of sequences that emit a residue.

    Returns a list of (bits, delta, gap_term, pairs):
      bits      indices of sequences that advance
      delta     tuple of 0/1 per sequence
      gap_term  score of all residue-vs-gap pairs in the column
      pairs     residue-vs-residue pairs (i < j) in the column
    """
    out = []
    for mask in range(1, 2 ** k):
        bits = [i for i in range(k) if mask >> i & 1]
        delta = tuple(1 if i in bits else 0 for i in range(k))
        gap_term = gap * len(bits) * (k - len(bits))
        out.append((bits, delta, gap_term, list(itertools.combinations(bits, 2))))
    return out


def _pair_tables(seqs, scoring):
    k = len(seqs)
    return {(i, j): scoring.pair_matrix(seqs[i], seqs[j]).tolist()
            for i in range(k) for j in range(i + 1, k)}


def _rows_from_path(seqs, deltas):
    """deltas: list of 0/1 tuples from first column to last."""
    pos, rows = [0] * len(seqs), [[] for _ in seqs]
    for d in deltas:
        for i, adv in enumerate(d):
            rows[i].append(seqs[i][pos[i]] if adv else GAP)
            pos[i] += adv
    return ["".join(r) for r in rows]


def exact_dp(seqs: list[str], scoring: Scoring, max_work: int = 30_000_000):
    """Full k-dimensional DP. Time O(2^k * k^2 * prod(lengths))."""
    k = len(seqs)
    dims = [len(s) + 1 for s in seqs]
    cells = math.prod(dims)
    if cells * (2 ** k - 1) > max_work:
        raise TooLarge(f"exact DP needs {cells:,} cells x {2**k - 1} moves; over budget")

    moves, T = _moves(k, scoring.gap), _pair_tables(seqs, scoring)
    strides = [math.prod(dims[i + 1:]) for i in range(k)]
    offsets = [sum(strides[b] for b in bits) for bits, *_ in moves]

    NEG = float("-inf")
    D = [NEG] * cells
    back = [0] * cells
    D[0] = 0.0
    for p, idx in enumerate(itertools.product(*(range(d) for d in dims))):
        if p == 0:
            continue
        best, arg = NEG, -1
        for m, (bits, _, gap_term, pairs) in enumerate(moves):
            if any(idx[b] == 0 for b in bits):
                continue
            v = D[p - offsets[m]] + gap_term
            for i, j in pairs:
                v += T[i, j][idx[i] - 1][idx[j] - 1]
            if v > best:
                best, arg = v, m
        D[p], back[p] = best, arg

    p, deltas = cells - 1, []
    while p:
        m = back[p]
        deltas.append(moves[m][1])
        p -= offsets[m]
    rows = _rows_from_path(seqs, deltas[::-1])
    return rows, {"score": D[-1], "cells_visited": cells, "cells_total": cells,
                  "moves": deltas[::-1]}


def carrillo_lipman(seqs: list[str], scoring: Scoring, lower_bound: float | None = None,
                    max_work: int = 6_000_000):
    """Exact MSA restricted to the Carrillo-Lipman region.

    Let opt(i, j) be the optimal pairwise score, U = sum of opt(i, j), and L the
    SP score of any known MSA (here: the better of center-star and progressive).
    Projecting an MSA onto a pair of rows never beats that pair's optimum, so an
    optimal MSA can only pass through cell (c_1..c_k) if, for every pair,

        best_pairwise_through(c_i, c_j) >= opt(i, j) - (U - L).

    Cells failing the test for any pair are never expanded. The result is still
    optimal; only the amount of work changes.
    """
    k = len(seqs)
    if lower_bound is None:
        lower_bound = max(scoring.sp_score(center_star(seqs, scoring)[0]),
                          scoring.sp_score(progressive(seqs, scoring)[0]))

    through, opt = {}, {}
    for i in range(k):
        for j in range(i + 1, k):
            F, B = forward_backward(seqs[i], seqs[j], scoring)
            through[i, j] = (F + B).tolist()
            opt[i, j] = float(F[-1, -1])
    upper = sum(opt.values())
    slack = upper - lower_bound + 1e-9
    thresholds = {pq: opt[pq] - slack for pq in opt}
    pair_list = list(opt)

    def admissible(cell):
        for i, j in pair_list:
            if through[i, j][cell[i]][cell[j]] < thresholds[i, j]:
                return False
        return True

    moves, T = _moves(k, scoring.gap), _pair_tables(seqs, scoring)
    lens = tuple(len(s) for s in seqs)
    start, end = (0,) * k, lens
    score, back = {start: 0.0}, {}
    ok = {start: True}
    heap = [start]            # lexicographic order is a topological order
    visited = 0
    while heap:
        cell = heapq.heappop(heap)
        visited += 1
        if visited * len(moves) > max_work:
            raise TooLarge(f"Carrillo-Lipman region exceeds {max_work // len(moves):,} cells "
                           f"x {len(moves)} moves; over budget")
        if cell == end:
            break
        base = score[cell]
        for m, (bits, delta, gap_term, pairs) in enumerate(moves):
            if any(cell[b] == lens[b] for b in bits):
                continue
            nxt = tuple(c + d for c, d in zip(cell, delta))
            good = ok.get(nxt)
            if good is None:
                good = ok[nxt] = admissible(nxt)
                if good:
                    heapq.heappush(heap, nxt)
            if not good:
                continue
            v = base + gap_term
            for i, j in pairs:
                v += T[i, j][nxt[i] - 1][nxt[j] - 1]
            if v > score.get(nxt, float("-inf")):
                score[nxt], back[nxt] = v, m

    cell, deltas = end, []
    while cell != start:
        delta = moves[back[cell]][1]
        deltas.append(delta)
        cell = tuple(c - d for c, d in zip(cell, delta))
    rows = _rows_from_path(seqs, deltas[::-1])
    return rows, {"score": score[end], "cells_visited": visited,
                  "cells_total": math.prod(n + 1 for n in lens),
                  "lower_bound": lower_bound, "upper_bound": upper,
                  "moves": deltas[::-1], "pair_optima": opt, "thresholds": thresholds}
