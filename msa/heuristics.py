"""Heuristic MSA: center-star and progressive (UPGMA guide tree).

Both functions also return the intermediate states the app steps through.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .pairwise import align_profiles, all_pairs
from .scoring import GAP, Scoring


def _merge_on_center(center: str, others: list[tuple[str, str]]) -> list[str]:
    """Merge pairwise alignments that share the same center sequence.

    `others` holds (center_row, other_row) pairs. Returns the center row followed
    by one row per pair. "Once a gap, always a gap": wherever any pairwise
    alignment opened a gap in the center, every row gets a column there.
    """
    n = len(center)
    ins, aligned = [], []
    for rc, ri in others:
        # characters inserted before center position p / aligned to position p
        before, at, p = [[] for _ in range(n + 1)], [GAP] * n, 0
        for x, y in zip(rc, ri):
            if x == GAP:
                before[p].append(y)
            else:
                at[p] = y
                p += 1
        ins.append(before); aligned.append(at)

    width = [max((len(b[p]) for b in ins), default=0) for p in range(n + 1)]
    rows = ["".join(GAP * width[p] + (center[p] if p < n else "") for p in range(n + 1))]
    for before, at in zip(ins, aligned):
        rows.append("".join("".join(before[p]).ljust(width[p], GAP) + (at[p] if p < n else "")
                            for p in range(n + 1)))
    return rows


def center_star(seqs: list[str], scoring: Scoring):
    """Center-star alignment.

    1. Compute all pairwise optimal alignments.
    2. Center = sequence with the largest total pairwise score to the others.
    3. Merge the center's pairwise alignments ("once a gap, always a gap").
    """
    k = len(seqs)
    S, _, alns = all_pairs(seqs, scoring)
    c = int(np.argmax(S.sum(axis=1)))
    order = [i for i in range(k) if i != c]
    to_center = {i: (alns[(c, i)] if c < i else alns[(i, c)][::-1]) for i in order}

    # stages[t]: the alignment after the first t+1 sequences have been added
    stages = []
    for t in range(1, len(order) + 1):
        members = [c] + order[:t]
        stages.append({"members": members,
                       "rows": _merge_on_center(seqs[c], [to_center[i] for i in order[:t]])})
    final = [None] * k
    for idx, row in zip(stages[-1]["members"], stages[-1]["rows"]):
        final[idx] = row
    return final, {"pairwise_scores": S, "center": c, "order": order,
                   "to_center": to_center, "stages": stages}


def progressive(seqs: list[str], scoring: Scoring):
    """Progressive alignment along a UPGMA guide tree.

    Distances are 1 - fractional identity from the optimal pairwise alignments.
    At each internal node the two child alignments are merged by profile-profile
    alignment that maximises the SP score between the two blocks.
    """
    k = len(seqs)
    S, D, _ = all_pairs(seqs, scoring)
    if k == 2:
        Z = np.array([[0, 1, D[0, 1], 2]])
    else:
        Z = linkage(squareform(D, checks=False), method="average")   # UPGMA

    clusters = {i: ([i], [seqs[i]]) for i in range(k)}
    merges = []
    for step, (a, b, dist, _) in enumerate(Z):
        ia, rows_a = clusters.pop(int(a))
        ib, rows_b = clusters.pop(int(b))
        cross, merged = align_profiles(rows_a, rows_b, scoring)
        clusters[k + step] = (ia + ib, merged)
        merges.append({"left": ia, "right": ib, "distance": float(dist),
                       "rows_left": rows_a, "rows_right": rows_b, "rows_merged": merged,
                       "cross_score": cross})
    order, rows = clusters[k + len(Z) - 1]
    final = [None] * k
    for idx, row in zip(order, rows):
        final[idx] = row
    return final, {"pairwise_scores": S, "distances": D, "linkage": Z, "merges": merges}
