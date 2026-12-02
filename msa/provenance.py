"""Where each gap in a finished MSA came from.

gap_origins(result, names) returns a grid shaped like result.rows: None for a
residue, (key, tooltip) for a gap. `key` groups gaps by source (one colour per
key in the app); `tooltip` describes the individual gap. Computed only from the
intermediate data the algorithms already return in `result.details`.
"""
from __future__ import annotations

from .scoring import GAP

Origin = tuple[str, str]


def gap_origins(result, names: list[str]) -> list[list[Origin | None]]:
    if result.algorithm == "Center-star":
        return _center_star(result.rows, result.details, names)
    if result.algorithm == "Progressive (UPGMA)":
        return _progressive(result.details, names)
    if result.algorithm in ("Exact DP", "Carrillo-Lipman"):
        return _lattice(result.rows, names)
    raise ValueError(f"no gap provenance for algorithm {result.algorithm!r}")


def _insertions(center_row: str, other_row: str) -> list[int]:
    """Residues of the other sequence inserted before each center position (n + 1 slots)."""
    counts, p = [0], 0
    for x in center_row:
        if x == GAP:
            counts[p] += 1
        else:
            p += 1
            counts.append(0)
    return counts


def _center_star(rows, d, names):
    c, order = d["center"], d["order"]
    ins = {s: _insertions(*d["to_center"][s]) for s in order}
    # opener of each final column where the center has a gap
    opener, p, o = {}, 0, 0
    for col, ch in enumerate(rows[c]):
        if ch == GAP:
            opener[col] = next(s for s in order if ins[s][p] > o)
            o += 1
        else:
            p, o = p + 1, 0
    out = []
    for i, row in enumerate(rows):
        orow = []
        for col, ch in enumerate(row):
            if ch != GAP:
                orow.append(None)
            elif col in opener:
                s = names[opener[col]]
                orow.append((f"column opened for {s}",
                             f"Column opened when {s} was added: once a gap, always a gap"))
            else:
                orow.append((f"pairwise: {names[i]} vs center",
                             f"Gap from the optimal pairwise alignment of {names[i]} "
                             f"with the center {names[c]}"))
        out.append(orow)
    return out


def _carry(old_rows, old_origins, new_rows, label):
    """Origins for one side of a merge: columns that are all-gap on this side are new."""
    out = [[] for _ in new_rows]
    q = 0
    for col in range(len(new_rows[0])):
        inserted = all(r[col] == GAP for r in new_rows)
        for r, orow in enumerate(out):
            orow.append(label if inserted else old_origins[r][q])
        q += not inserted
    assert q == len(old_rows[0])
    return out


def _progressive(d, names):
    merges, Z = d["merges"], d["linkage"]
    k = len(merges) + 1
    clusters = {}   # cluster id -> (member indices, origin grid)
    for i in range(k):
        clusters[i] = ([i], None)
    for t, (m, (a, b, *_)) in enumerate(zip(merges, Z), start=1):
        label = (f"merge {t}",
                 f"Inserted at merge {t}: ({', '.join(names[x] for x in m['left'])}) + "
                 f"({', '.join(names[x] for x in m['right'])})")
        nl = len(m["rows_left"])
        merged = m["rows_merged"]
        sides = []
        for (cid, old_rows, new_rows) in ((int(a), m["rows_left"], merged[:nl]),
                                          (int(b), m["rows_right"], merged[nl:])):
            _, grid = clusters.pop(cid)
            if grid is None:
                grid = [[None] * len(old_rows[0])]
            sides += _carry(old_rows, grid, new_rows, label)
        clusters[k + t - 1] = (m["left"] + m["right"], sides)
    members, grid = clusters.popitem()[1]
    out = [None] * k
    for idx, orow in zip(members, grid):
        out[idx] = orow
    return out


def _lattice(rows, names):
    out = [[] for _ in rows]
    for col in range(len(rows[0])):
        adv = [names[i] for i, r in enumerate(rows) if r[col] != GAP]
        gapped = [names[i] for i, r in enumerate(rows) if r[col] == GAP]
        tip = f"Column {col + 1}: {', '.join(adv)} advance; {', '.join(gapped)} gap"
        for i, r in enumerate(rows):
            out[i].append(("lattice move", tip) if r[col] == GAP else None)
    return out
