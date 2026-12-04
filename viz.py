"""Rendering helpers for the Streamlit app (HTML snippets and matplotlib figures)."""
from __future__ import annotations

import html
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from msa import GAP

# ----------------------------------------------------------------- colours
NUCLEOTIDE = {"A": "#8fd694", "C": "#9ec5fe", "G": "#ffd966", "T": "#f4a6a6", "U": "#f4a6a6"}
PROTEIN_GROUPS = {"AVLIMFWC": "#9ec5fe", "KR": "#f4a6a6", "DE": "#d9a6f4",
                  "STNQ": "#8fd694", "G": "#ffcc99", "P": "#ffe680", "HY": "#99e0e0"}
PATH, CURRENT, NEW_GAP = "#ffd966", "#ff8a65", "#ffe08a"
ALGO_COLOURS = {"Exact DP": "C0", "Carrillo-Lipman": "C1", "Center-star": "C2",
                "Progressive (UPGMA)": "C3"}
BARS = " ▁▂▃▄▅▆▇█"


def residue_colour(ch: str, protein: bool) -> str:
    ch = ch.upper()
    if ch == GAP:
        return "transparent"
    if not protein:
        return NUCLEOTIDE.get(ch, "#dddddd")
    return next((c for group, c in PROTEIN_GROUPS.items() if ch in group), "#dddddd")


# ----------------------------------------------------------------- alignment view
def column_stats(rows):
    """Per column: (consensus residue, conservation in [0, 1]).

    Conservation = share of rows holding the most common residue (gaps count
    against it). Consensus is a gap when more than half the rows have a gap.
    """
    out = []
    for c in range(len(rows[0])):
        col = [r[c].upper() for r in rows]
        residues = Counter(x for x in col if x != GAP)
        if not residues or col.count(GAP) > len(col) / 2:
            out.append((GAP, residues.most_common(1)[0][1] / len(col) if residues else 0.0))
        else:
            ch, n = residues.most_common(1)[0]
            out.append((ch, n / len(col)))
    return out


def alignment_html(names, rows, protein, highlight_cols=(), tracks=True, mode="Residue colours",
                   caption="") -> str:
    """Coloured alignment with ruler, conservation and consensus tracks.

    highlight_cols: columns to mark (used to show gap columns a step just opened).
    mode: "Residue colours", "Dim variable columns" or "Dots for consensus matches".
    """
    width = len(rows[0])
    pad = max(max(map(len, names)), len("consensus") if tracks else 0) + 2
    stats = column_stats(rows)
    hl = set(highlight_cols)

    def cell(ch, c):
        bg = residue_colour(ch, protein)
        shown, style = ch, "color:#111"
        if c in hl:
            style += f";box-shadow:inset 0 -3px 0 {CURRENT}"
            if ch == GAP:
                bg = NEW_GAP
        if mode == "Dim variable columns" and stats[c][1] < 1 and ch != GAP:
            bg, style = "transparent", style.replace("#111", "#999")
        if mode == "Dots for consensus matches" and ch != GAP and ch.upper() == stats[c][0]:
            shown, bg = "·", "transparent"
        return f'<span style="background:{bg};{style}">{html.escape(shown)}</span>'

    lines = []
    if tracks:
        ruler = [" "] * width
        for c in range(9, width, 10):
            label = str(c + 1)
            ruler[c - len(label) + 1:c + 1] = label
        lines.append(f'<span style="opacity:.6">{"".ljust(pad)}{"".join(ruler)}</span>')
    for name, row in zip(names, rows):
        lines.append(html.escape(name.ljust(pad)) + "".join(cell(ch, c) for c, ch in enumerate(row)))
    if tracks:
        cons = "".join(BARS[round(v * 8)] for _, v in stats)
        lines.append(f'<span style="opacity:.6">{"conserv.".ljust(pad)}</span>'
                     f'<span style="color:#2a9d8f">{cons}</span>')
        lines.append(f'<span style="opacity:.6">{"consensus".ljust(pad)}'
                     f'{"".join(ch for ch, _ in stats)}</span>')
    note = f'<div style="font-size:12px;opacity:.7">{html.escape(caption)}</div>' if caption else ""
    # one <div> per row: Streamlit's markdown collapses newlines inside <pre>
    body = "".join(f'<div style="white-space:pre">{line}</div>' for line in lines)
    return ('<div style="overflow-x:auto;font-family:monospace;font-size:14px;line-height:1.4;'
            f'margin:4px 0 2px 0">{body}</div>{note}')


GAP_PALETTE = ["#c7b8ea", "#f7c6a3", "#a8d8ea", "#f6a6c1", "#b5e3b0", "#e8d48b",
               "#9fb7e8", "#d6b2a2"]


def alignment_blocks_html(names, rows, protein, origins=None, width=60,
                          mode="Residue colours", caption="") -> str:
    """Alignment wrapped into blocks of `width` columns, like one written out by hand.

    Each line: name, first residue position, the block's columns, last residue position.
    origins: grid shaped like rows, None for residues and (key, tooltip) for gaps;
    gaps are coloured by key, the tooltip shows on hover, and a legend follows.
    """
    total = len(rows[0])
    pad = max(max(map(len, names)), len("consensus")) + 1
    stats = column_stats(rows)
    colour_of = {}
    if origins:
        for orow in origins:
            for org in orow:
                if org and org[0] not in colour_of:
                    colour_of[org[0]] = GAP_PALETTE[len(colour_of) % len(GAP_PALETTE)]

    # 1-based residue number of every cell (0 for gaps) and residues per row
    resno, nres = [], []
    for row in rows:
        k, out = 0, []
        for ch in row:
            k += ch != GAP
            out.append(k if ch != GAP else 0)
        resno.append(out); nres.append(k)

    def cell(r, c):
        ch = rows[r][c]
        if ch == GAP:
            org = origins[r][c] if origins else None
            bg = colour_of[org[0]] if org else NEW_GAP
            tip = (f"{org[1]} · column {c + 1}" if org
                   else f"{names[r]} · gap · column {c + 1}")
            return (f'<span style="background:{bg};color:#555" '
                    f'title="{html.escape(tip)}">-</span>')
        bg, colour, shown = residue_colour(ch, protein), "#111", ch
        if mode == "Dim variable columns" and stats[c][1] < 1:
            bg, colour = "transparent", "#999"
        if mode == "Dots for consensus matches" and ch.upper() == stats[c][0]:
            shown, bg = "·", "transparent"
        cons, share = stats[c]
        tip = (f"{names[r]} · {ch} · residue {resno[r][c]} of {nres[r]} · column {c + 1} · "
               f"consensus {cons}, {share:.0%} conserved")
        return (f'<span style="background:{bg};color:{colour}" '
                f'title="{html.escape(tip)}">{html.escape(shown)}</span>')

    done = [0] * len(rows)          # residues of each row shown so far
    lines = []
    for lo in range(0, total, width):
        hi = min(lo + width, total)
        for r, name in enumerate(names):
            n = sum(ch != GAP for ch in rows[r][lo:hi])
            start = done[r] + 1 if n else done[r]
            done[r] += n
            end = str(done[r]) if n else ""
            lines.append(html.escape(name.ljust(pad)) + f"{start:>5} "
                         + "".join(cell(r, c) for c in range(lo, hi)) + f"  {end}")
        cons = "".join(BARS[round(v * 8)] for _, v in stats[lo:hi])
        lines.append(f'<span style="opacity:.6">{"conserv.".ljust(pad)}{"":>5} </span>'
                     f'<span style="color:#2a9d8f">{cons}</span>')
        lines.append(f'<span style="opacity:.6">{"consensus".ljust(pad)}{"":>5} '
                     f'{"".join(ch for ch, _ in stats[lo:hi])}</span>')
        lines.append(" ")
    body = "".join(f'<div style="white-space:pre">{line}</div>' for line in lines)
    legend = ""
    if colour_of:
        items = "".join(f'<span style="margin-right:14px;white-space:nowrap">'
                        f'<span style="background:{col};padding:0 6px;margin-right:4px">-</span>'
                        f'{html.escape(key)}</span>' for key, col in colour_of.items())
        legend = f'<div style="font-size:12px;margin-top:2px"><b>Gap sources:</b> {items}</div>'
    note = f'<div style="font-size:12px;opacity:.7">{html.escape(caption)}</div>' if caption else ""
    style = ("<style>.msa-blocks span[title]{cursor:help}"
             ".msa-blocks span[title]:hover{outline:2px solid #222;outline-offset:-1px}</style>")
    return (f'{style}<div class="msa-blocks" style="overflow-x:auto;font-family:monospace;'
            f'font-size:13px;line-height:1.4;margin:4px 0 2px 0">{body}</div>{legend}{note}')


def new_columns(before: str, after: str) -> list[int]:
    """Columns of `after` that were inserted relative to `before` (same sequence,
    `after` has extra gap columns)."""
    cols, q = [], 0
    for c, ch in enumerate(after):
        if q < len(before) and before[q] == ch:
            q += 1
        else:
            cols.append(c)
    return cols


# ----------------------------------------------------------------- DP table
def dp_pointers(M, H, del_cost, ins_cost, i, j):
    """Which predecessors achieve H[i, j]: subset of 'diag', 'up', 'left'."""
    out = []
    if i > 0 and j > 0 and np.isclose(H[i, j], H[i - 1, j - 1] + M[i - 1, j - 1]):
        out.append("diag")
    if i > 0 and np.isclose(H[i, j], H[i - 1, j] + del_cost[i - 1]):
        out.append("up")
    if j > 0 and np.isclose(H[i, j], H[i, j - 1] + ins_cost[j - 1]):
        out.append("left")
    return out


def path_cells(path):
    """DP cells visited by a traceback path, from (0, 0) to (n, m)."""
    cells, i, j = [(0, 0)], 0, 0
    for a, b in path:
        i += a >= 0
        j += b >= 0
        cells.append((i, j))
    return cells


def dp_table_html(a: str, b: str, M, H, gap: float, path, step: int | None = None) -> str:
    """The Needleman-Wunsch table for sequences a (rows) and b (columns).

    Cells are filled row by row; `step` is the row-major index of the last filled
    cell (None = all). Arrows mark every predecessor that achieves the maximum.
    The traceback is highlighted once the table is complete.
    """
    n, m = len(a), len(b)
    last = (n + 1) * (m + 1) - 1
    step = last if step is None else step
    done = step >= last
    on_path = set(path_cells(path)) if done else set()
    dc, ic = np.full(n, gap), np.full(m, gap)
    arrow = {"diag": "↖", "up": "↑", "left": "←"}
    td = ("border:1px solid #bbb;width:38px;height:38px;text-align:center;padding:0;"
          "font-family:monospace;font-size:12px;color:#111;")
    th = td + "background:#eee;font-weight:bold;"

    out = ['<div style="overflow:auto;max-height:640px"><table style="border-collapse:collapse">',
           f'<tr><th style="{th}"></th><th style="{th}">–</th>'
           + "".join(f'<th style="{th}">{html.escape(ch)}</th>' for ch in b) + "</tr>"]
    for i in range(n + 1):
        row = [f'<th style="{th}">{html.escape(a[i - 1]) if i else "–"}</th>']
        for j in range(m + 1):
            flat = i * (m + 1) + j
            if flat > step:
                row.append(f'<td style="{td}background:#f6f6f6"></td>')
                continue
            bg = PATH if (i, j) in on_path else "#ffffff"
            border = f"outline:3px solid {CURRENT};outline-offset:-3px;" if flat == step and not done else ""
            arrows = "".join(arrow[p] for p in dp_pointers(M, H, dc, ic, i, j))
            row.append(f'<td style="{td}background:{bg};{border}">'
                       f'<div style="font-size:9px;line-height:10px;height:10px;color:#666">{arrows}</div>'
                       f"<div>{H[i, j]:g}</div></td>")
        out.append("<tr>" + "".join(row) + "</tr>")
    out.append("</table></div>")
    return "".join(out)


def dp_cell_explanation(a, b, M, H, gap, step) -> str:
    """Markdown explaining how the cell at row-major index `step` was computed."""
    m = len(b)
    i, j = divmod(step, m + 1)
    if i == 0 and j == 0:
        return "**Cell (0, 0)** = 0: two empty prefixes."
    if i == 0:
        return f"**Row 0**: `{b[:j]}` against nothing, so {j} gap(s): {j} × {gap:g} = **{H[i, j]:g}**."
    if j == 0:
        return f"**Column 0**: `{a[:i]}` against nothing, so {i} gap(s): {i} × {gap:g} = **{H[i, j]:g}**."
    x, y = a[i - 1], b[j - 1]
    d, u, l = H[i - 1, j - 1] + M[i - 1, j - 1], H[i - 1, j] + gap, H[i, j - 1] + gap
    kind = "match" if x == y else "mismatch"
    return (f"**Cell ({i}, {j})**: best score for `{a[:i]}` vs `{b[:j]}`\n\n"
            f"- ↖ align `{x}` with `{y}` ({kind}): {H[i-1, j-1]:g} + {M[i-1, j-1]:g} = **{d:g}**\n"
            f"- ↑ `{x}` against a gap: {H[i-1, j]:g} + {gap:g} = **{u:g}**\n"
            f"- ← `{y}` against a gap: {H[i, j-1]:g} + {gap:g} = **{l:g}**\n\n"
            f"Maximum = **{H[i, j]:g}**")


def score_matrix_html(S, names, highlight_row=None, total_label="Total") -> str:
    """Pairwise score matrix with a row-sum column; one row can be highlighted."""
    td = "border:1px solid #bbb;padding:4px 8px;text-align:right;font-family:monospace;font-size:12px;color:#111;"
    head = "".join(f'<th style="{td}background:#eee">{html.escape(n)}</th>' for n in names)
    out = [f'<table style="border-collapse:collapse"><tr><th style="{td}background:#eee"></th>{head}'
           f'<th style="{td}background:#ddd">{total_label}</th></tr>']
    totals = S.sum(axis=1)
    for i, n in enumerate(names):
        bg = PATH if i == highlight_row else "#fff"
        cells = "".join(f'<td style="{td}background:{bg}">{"–" if i == j else f"{S[i, j]:g}"}</td>'
                        for j in range(len(names)))
        out.append(f'<tr><th style="{td}background:#eee">{html.escape(n)}</th>{cells}'
                   f'<td style="{td}background:{bg};font-weight:bold">{totals[i]:g}</td></tr>')
    return "".join(out) + "</table>"


# ----------------------------------------------------------------- figures
def projected_path(row_i: str, row_j: str):
    """Path of an MSA projected onto the DP plane of rows i and j: arrays (ys, xs)."""
    ys, xs, y, x = [0], [0], 0, 0
    for a, b in zip(row_i, row_j):
        if a == GAP and b == GAP:
            continue
        y += a != GAP
        x += b != GAP
        ys.append(y); xs.append(x)
    return np.array(ys), np.array(xs)


def fig_dp_heatmap(H, path, xlabel, ylabel, title):
    """DP table as a heatmap with the traceback drawn on top (for large tables)."""
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(H, cmap="viridis", aspect="auto")
    cells = np.array(path_cells(path))
    ax.plot(cells[:, 1], cells[:, 0], color="white", lw=2.5)
    ax.plot(cells[:, 1], cells[:, 0], color="#e63946", lw=1.3, label="traceback")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.colorbar(im, fraction=0.046, label="best score of prefixes")
    fig.tight_layout()
    return fig


def fig_pair_plane(through, opt_path, msa_paths, name_i, name_j, threshold=None,
                   opt_label="pairwise optimum"):
    """One pairwise DP plane.

    through     F + B: best pairwise score of any alignment through each cell
    opt_path    cells of the optimal pairwise alignment
    msa_paths   {label: (ys, xs)} projections of MSAs onto this plane
    threshold   if given, cells with through >= threshold form the
                Carrillo-Lipman region for this pair (outlined)
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(through, cmap="Greys", aspect="auto")
    if threshold is not None:
        region = np.ma.masked_where(through < threshold, np.ones_like(through))
        ax.imshow(region, cmap="Wistia", alpha=0.55, aspect="auto", vmin=0, vmax=1)
        ax.plot([], [], "s", color="#f4a300", alpha=.6, label="Carrillo–Lipman region")
    cells = np.array(opt_path)
    ax.plot(cells[:, 1], cells[:, 0], color="black", lw=1.2, ls="--", label=opt_label)
    for label, (ys, xs) in msa_paths.items():
        ax.plot(xs, ys, lw=1.8, color=ALGO_COLOURS.get(label, "C4"), label=label)
    ax.set(xlabel=f"position in {name_j}", ylabel=f"position in {name_i}")
    ax.legend(fontsize=7, loc="lower left")
    fig.colorbar(im, fraction=0.046, label="best pairwise score through cell")
    fig.tight_layout()
    return fig


def fig_lattice_3d(results, names):
    """Paths of three-sequence alignments through the 3-D DP lattice."""
    fig = plt.figure(figsize=(5.5, 4.6))
    ax = fig.add_subplot(projection="3d")
    for label, rows in results.items():
        pts = np.cumsum([[ch != GAP for ch in col] for col in zip(*rows)], axis=0)
        pts = np.vstack([[0, 0, 0], pts])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], lw=1.8, label=label,
                color=ALGO_COLOURS.get(label, "C4"))
    ax.set(xlabel=names[0], ylabel=names[1], zlabel=names[2])
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig
