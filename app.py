"""Streamlit front end:  streamlit run app.py"""
from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.cluster.hierarchy import dendrogram

import msa
import viz
from msa import ALGORITHMS, EXACT, GAP
from msa.data import DNA, PROTEIN
from msa.pairwise import forward_backward, pair_dp, profile_dp
from msa.provenance import gap_origins

st.set_page_config(page_title="MSA Visualizer", layout="wide")

# A small family where the methods disagree: optimum 29, progressive 25, center-star 23.
EXAMPLE = """>seq1
GCGACGCCGCCA
>seq2
GAGGACGCCCCCA
>seq3
GCGATCGCCCTACA
>seq4
GCGGACGCTCCCA
"""
MAX_TABLE = 40          # longest sequence shown as a cell-by-cell DP table


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def html(block: str):
    st.markdown(block, unsafe_allow_html=True)


# ================================================================ input
st.title("Interactive Multiple Sequence Alignment Visualizer")
st.markdown("**CS 466 final project** by Harsha Venkatesh and Utkarsh Singh")
st.caption("Exact DP · Carrillo–Lipman · center-star · progressive (UPGMA), "
           "all scored with the same sum-of-pairs objective.")

reference = None
source = st.radio("Sequences", ["Paste FASTA", "Upload FASTA", "Synthetic family"],
                  horizontal=True)
if source == "Paste FASTA":
    names, raw = msa.read_fasta(st.text_area("FASTA", EXAMPLE, height=180))
elif source == "Upload FASTA":
    up = st.file_uploader("FASTA file (aligned files are used as a reference)")
    names, raw = msa.read_fasta(up.getvalue().decode()) if up else ([], [])
else:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kind = c1.selectbox("Alphabet", ["DNA", "Protein"])
    k = c2.slider("Number of sequences", 2, 12, 4)
    length = c3.slider("Ancestor length", 5, 200, 20)
    sub = c4.slider("Substitution rate", 0.0, 0.6, 0.15, 0.01)
    indel = c5.slider("Indel rate", 0.0, 0.4, 0.10, 0.01)
    seed = c6.number_input("Seed", 0, 10_000, 0)
    raw, reference = msa.simulate_family(k, length, sub, indel,
                                         DNA if kind == "DNA" else PROTEIN, seed=seed)
    names = [f"seq{i + 1}" for i in range(k)]

seqs = msa.ungap(raw)
if raw and reference is None and any(GAP in r for r in raw) and len({len(r) for r in raw}) == 1:
    reference = raw                      # an aligned FASTA doubles as the reference

is_protein = bool(seqs) and "BLOSUM" in msa.guess_scoring(seqs).name
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
scheme = c1.selectbox("Substitution scores", ["DNA match/mismatch", "BLOSUM62"],
                      index=int(is_protein))
if scheme == "BLOSUM62":
    params = (c2.number_input("Gap penalty", -20.0, 0.0, -4.0, 0.5),)
    scoring = msa.blosum62_scoring(*params)
else:
    params = (c2.number_input("Match", 0.0, 10.0, 1.0, 0.5),
              c3.number_input("Mismatch", -10.0, 0.0, -1.0, 0.5),
              c4.number_input("Gap", -20.0, 0.0, -2.0, 0.5))
    scoring = msa.dna_scoring(*params)

enough = len(seqs) >= 2
if not enough:
    st.info("Provide at least two sequences.")

# ================================================================ run (on click only)
sig = (tuple(names), tuple(seqs), scheme, params,
       tuple(reference) if reference is not None else None)
if enough and st.button("Generate visualization", type="primary"):
    results, skipped = {}, {}
    for name in ALGORITHMS:
        try:
            with st.spinner(f"Running {name}…"):
                results[name] = msa.run(name, seqs, scoring)
        except msa.TooLarge as e:
            skipped[name] = str(e)
    st.session_state["run"] = dict(sig=sig, seqs=seqs, names=names, scoring=scoring,
                                   protein=scheme == "BLOSUM62", reference=reference,
                                   results=results, skipped=skipped)

run = st.session_state.get("run")
if run is None:
    st.stop()
if enough and run["sig"] != sig:
    st.info("Input changed — click Generate visualization to update.")
seqs, names, scoring, protein, reference, results, skipped = (
    run[key] for key in ("seqs", "names", "scoring", "protein", "reference", "results", "skipped"))
K = len(seqs)
PAIRS = list(itertools.combinations(range(K), 2))
mode, block_width = "Residue colours", 50


def aln(rows, row_names=None, highlight=(), caption="", tracks=True):
    html(viz.alignment_html(row_names or names, rows, protein, highlight, tracks, mode, caption))


def aln_result(r, caption=""):
    """A finished alignment, wrapped into blocks, with gaps coloured by where they came from."""
    html(viz.alignment_blocks_html(names, r.rows, protein, gap_origins(r, names), block_width,
                                   mode, caption))


# ================================================================ stacked alignments
st.write(f"**{K} sequences**, lengths {min(map(len, seqs))}–{max(map(len, seqs))} · "
         f"scoring: {scoring.name} · hover over any letter for details; gaps say which step created them")
optimum = next((r.sp_score for n, r in results.items() if n in EXACT), None)
# ---------------------------------------------------------------- comparison table
if results:
    table = []
    for name, r in results.items():
        row = {"Algorithm": name, "SP score": r.sp_score,
               "Gap to optimum": None if optimum is None else optimum - r.sp_score,
               "Runtime (ms)": 1000 * r.runtime, "Columns": len(r.rows[0])}
        if reference is not None:
            row.update(msa.reference_scores(r.rows, reference))
        if "cells_visited" in r.details:
            row["DP cells visited"] = r.details["cells_visited"]
        table.append(row)
    st.subheader("Runtime and quality")
    st.dataframe(pd.DataFrame(table).set_index("Algorithm"), width="stretch")
    notes = ["Runtimes are wall-clock times from this single run and vary between clicks; "
             "`python benchmark.py` averages them across input sizes."]
    if optimum is None:
        notes.append("No exact method ran, so the optimal SP score is unknown for this input.")
    if reference is not None:
        notes.append("SPS / TC: fraction of reference residue pairs / reference columns recovered.")
    if notes:
        st.caption(" ".join(notes))

grid = st.columns(2, gap="medium") + st.columns(2, gap="medium")   # 2 x 2: one cell per method
for cell, name in zip(grid, ALGORITHMS):
    with cell, st.container(border=True):       # a box around each method keeps the four apart
        if name in skipped:
            st.markdown(f"#### {name}")
            st.caption(f"Skipped: {skipped[name]}. Try fewer or shorter sequences.")
            continue
        r = results[name]
        st.markdown(f"#### {name}")
        m1, m2, m3 = st.columns(3)
        m1.metric("SP score", f"{r.sp_score:g}")
        m2.metric("Gap to optimum", "—" if optimum is None else f"{optimum - r.sp_score:g}",
                  help="Optimal SP score minus this method's. 0 means optimal.")
        m3.metric("Runtime", f"{1000 * r.runtime:,.1f} ms")
        if reference is not None:
            acc = msa.reference_scores(r.rows, reference)
            m4, m5, _ = st.columns(3)
            m4.metric("SPS", f"{acc['SPS']:.2f}",
                      help="Fraction of reference residue pairs this alignment recovers.")
            m5.metric("TC", f"{acc['TC']:.2f}",
                      help="Fraction of reference columns this alignment reproduces exactly.")
        aln_result(r)

show_steps = st.toggle("Show how it was built")


def pair_picker(key, default=0):
    return st.selectbox("Pair of sequences", PAIRS, index=default, key=key,
                        format_func=lambda p: f"{names[p[0]]} vs {names[p[1]]}")


def plane_view(key, labels, threshold_of=None):
    """Projection of the chosen alignments onto one pairwise DP plane."""
    i, j = pair_picker(key)
    F, B = forward_backward(seqs[i], seqs[j], scoring)
    _, _, path = pair_dp(seqs[i], seqs[j], scoring)
    paths = {n: viz.projected_path(results[n].rows[i], results[n].rows[j]) for n in labels}
    thr = threshold_of[(i, j)] if threshold_of else None
    c1, c2 = st.columns([3, 2])
    with c1:
        show(viz.fig_pair_plane(F + B, viz.path_cells(path), paths, names[i], names[j], thr))
    with c2:
        st.markdown(f"**Pairwise optimum:** {F[-1, -1]:g}")
        for n in labels:
            induced = scoring.sp_score([results[n].rows[i], results[n].rows[j]])
            st.markdown(f"**{n}** induces a pairwise alignment scoring {induced:g} "
                        f"({F[-1, -1] - induced:g} below the pairwise optimum)")
        st.caption("Each MSA, restricted to two rows, is a path through that pair's DP matrix. "
                   "The dashed line is the best path for the pair alone; an MSA has to "
                   "compromise between all pairs, so its path can drift away from it.")


if show_steps:
    # ================================================================ step-by-step views
    st.subheader("Step-by-step views")
    tab_names = ["Pairwise DP"] + list(results) + (["Reference"] if reference is not None else [])
    tabs = dict(zip(tab_names, st.tabs(tab_names)))

    # ---------------------------------------------------------------- pairwise DP explorer
    with tabs["Pairwise DP"]:
        st.markdown("Every method here is built on Needleman–Wunsch. Pick two sequences and drag the "
                    "slider to fill the table one cell at a time.")
        i, j = pair_picker("dp_pair")
        a, b = seqs[i], seqs[j]
        M, H, path = pair_dp(a, b, scoring)
        cells = (len(a) + 1) * (len(b) + 1)
        if max(len(a), len(b)) <= MAX_TABLE:
            step = st.slider("Cells filled", 1, cells, cells, key="dp_step",
                             help="Cells are filled row by row. At the last step the traceback is shown.") - 1
            left, right = st.columns([3, 2])
            with left:
                html(viz.dp_table_html(a, b, M, H, scoring.gap, path, step))
                st.caption(f"Rows: {names[i]} · columns: {names[j]} · arrows mark every predecessor "
                           "that achieves the cell's maximum.")
            with right:
                if step < cells - 1:
                    st.markdown(viz.dp_cell_explanation(a, b, M, H, scoring.gap, step))
                else:
                    st.markdown(f"**Table complete.** Optimal score = **{H[-1, -1]:g}** (bottom-right "
                                "cell). The highlighted cells are the traceback: follow the arrows "
                                "from the bottom-right corner back to (0, 0).\n\n"
                                "↖ aligns two residues · ↑ puts a gap in the column sequence · "
                                "← puts a gap in the row sequence.")
                    ra = "".join(a[x] if x >= 0 else GAP for x, _ in path)
                    rb = "".join(b[y] if y >= 0 else GAP for _, y in path)
                    aln([ra, rb], [names[i], names[j]], tracks=False)
        else:
            st.info(f"Sequences longer than {MAX_TABLE} are shown as a heatmap instead of a table.")
            show(viz.fig_dp_heatmap(H, path, names[j], names[i], f"Optimal score {H[-1, -1]:g}"))

    # ---------------------------------------------------------------- center-star
    if "Center-star" in results:
        with tabs["Center-star"]:
            r = results["Center-star"]; d = r.details
            c = d["center"]
            st.markdown("#### Step 1 · Score every pair, pick the center")
            left, right = st.columns([3, 2])
            with left:
                html(viz.score_matrix_html(d["pairwise_scores"], names, c))
            right.markdown(f"Each entry is an optimal Needleman–Wunsch score. The center is the "
                           f"sequence with the highest row total: **{names[c]}** "
                           f"({d['pairwise_scores'].sum(axis=1)[c]:g}).")

            st.markdown("#### Step 2 · Add the other sequences one at a time")
            order = d["order"]
            t = st.slider("Sequences added to the center", 1, len(order), 1, key="star_step") \
                if len(order) > 1 else 1
            new = order[t - 1]
            stage = d["stages"][t - 1]
            rc, rn = d["to_center"][new]
            left, right = st.columns(2)
            with left:
                st.markdown(f"**2a.** Optimal pairwise alignment of the center with **{names[new]}** "
                            f"(score {d['pairwise_scores'][c, new]:g})")
                aln([rc, rn], [names[c], names[new]], tracks=False)
            with right:
                st.markdown("**2b.** Merge it into the alignment so far. *Once a gap, always a gap:* "
                            "a gap this pair needs in the center becomes a new column for every row.")
                before = d["stages"][t - 2]["rows"][0] if t > 1 else seqs[c]
                added = viz.new_columns(before, stage["rows"][0])
                aln(stage["rows"], [names[m] for m in stage["members"]], highlight=added, tracks=False,
                    caption=(f"{len(added)} new gap column(s) opened at this step (underlined)."
                             if added else "No new gap columns needed at this step."))
            st.caption("Only alignments *to the center* are optimal. Pairs of non-center sequences "
                       "are aligned indirectly through the center, which is where score is lost.")
            with st.expander("How this alignment sits in each pairwise DP matrix"):
                plane_view("star_plane", ["Center-star"])

    # ---------------------------------------------------------------- progressive
    PROG = "Progressive (UPGMA)"
    if PROG in results:
        with tabs[PROG]:
            r = results[PROG]; d = r.details
            st.markdown("#### Step 1 · Distances from pairwise alignments")
            left, right = st.columns([3, 2])
            with left:
                html(viz.score_matrix_html(np.round(d["distances"], 3), names, total_label="Sum"))
            right.markdown("Distance = 1 − fractional identity of the optimal pairwise alignment. "
                           "UPGMA repeatedly joins the two closest clusters (average linkage).")

            st.markdown("#### Step 2 · Follow the guide tree, merging profiles")
            merges = d["merges"]
            t = st.slider("Merge step", 1, len(merges), 1, key="prog_step") if len(merges) > 1 else 1
            m = merges[t - 1]
            left_names = [names[x] for x in m["left"]]
            right_names = [names[x] for x in m["right"]]
            c1, c2 = st.columns([2, 3])
            with c1:
                fig, ax = plt.subplots(figsize=(4.2, 0.4 * K + 1.6))
                current = K + t - 1
                dendrogram(d["linkage"], labels=names, orientation="left", ax=ax,
                           link_color_func=lambda node: "#e63946" if node == current
                           else ("#333333" if node < current else "#cccccc"))
                ax.set_xlabel("distance")
                ax.set_title(f"Guide tree · merge {t} of {len(merges)} in red", fontsize=10)
                fig.tight_layout()
                show(fig)
            with c2:
                st.markdown(f"**Merging** ({', '.join(left_names)}) **with** ({', '.join(right_names)}) "
                            f"at distance {m['distance']:.3f}")
                st.markdown("Left block"); aln(m["rows_left"], left_names, tracks=False)
                st.markdown("Right block"); aln(m["rows_right"], right_names, tracks=False)

            Mp, Hp, pp = profile_dp(m["rows_left"], m["rows_right"], scoring)
            c1, c2 = st.columns([2, 3])
            with c1:
                show(viz.fig_dp_heatmap(Hp, pp, "column of right block", "column of left block",
                                        "Profile–profile DP"))
            with c2:
                st.markdown("**Profile–profile alignment.** Same recurrence as Needleman–Wunsch, but "
                            "each step aligns whole *columns*: the score of two columns is the sum of "
                            "scores over all cross pairs of residues, and a gap costs the gap penalty "
                            "for every residue it faces.")
                nl = len(m["rows_left"])
                gap_left = [c for c in range(len(m["rows_merged"][0]))
                            if all(row[c] == GAP for row in m["rows_merged"][:nl])]
                gap_right = [c for c in range(len(m["rows_merged"][0]))
                             if all(row[c] == GAP for row in m["rows_merged"][nl:])]
                aln(m["rows_merged"], left_names + right_names, highlight=gap_left + gap_right,
                    tracks=False,
                    caption=f"Merged block: cross-block SP score {m['cross_score']:g}. Underlined "
                            "columns are gaps inserted into a whole block at this step.")
            st.caption("Each block is frozen once built: later merges can only add whole gap columns "
                       "to it, so an early mistake is never repaired.")
            with st.expander("How this alignment sits in each pairwise DP matrix"):
                plane_view("prog_plane", [PROG])


    # ---------------------------------------------------------------- exact methods
    def moves_table(r):
        """One row per alignment column = one move through the k-dimensional lattice."""
        cols = scoring.sp_columns(r.rows)
        pos, out = [0] * K, []
        for c, move in enumerate(r.details["moves"]):
            pos = [p + m for p, m in zip(pos, move)]
            out.append({"Column": c + 1, "Residues": "".join(row[c] for row in r.rows),
                        "Sequences that advance": ", ".join(names[x] for x in range(K) if move[x]),
                        "Lattice cell reached": str(tuple(pos)), "Column SP": cols[c],
                        "Running SP": cols[: c + 1].sum()})
        return pd.DataFrame(out).set_index("Column")


    def lattice_view(key):
        if K == 3:
            st.markdown("**Paths through the 3-D lattice.** With three sequences the DP table is a "
                        "cube; every alignment is a monotone path from one corner to the opposite one.")
            show(viz.fig_lattice_3d({n: res.rows for n, res in results.items()}, names))
        else:
            st.caption(f"The DP lattice has {K} dimensions, so it is shown through its pairwise "
                       "projections below.")


    if "Exact DP" in results:
        with tabs["Exact DP"]:
            r = results["Exact DP"]; d = r.details
            st.markdown("#### The lattice: one axis per sequence")
            c1, c2, c3 = st.columns(3)
            c1.metric("Cells", f"{d['cells_total']:,}",
                      " × ".join(str(len(s) + 1) for s in seqs), delta_color="off", delta_arrow="off")
            c2.metric("Moves per cell", 2 ** K - 1, "non-empty subsets of sequences", delta_color="off", delta_arrow="off")
            c3.metric("Optimal SP score", f"{r.sp_score:g}")
            st.markdown("Cell (i₁, …, iₖ) holds the best SP score for aligning the first i₁, …, iₖ "
                        "residues. A move chooses which sequences emit a residue in the next column; "
                        "the others get a gap. With two sequences this is exactly the table in the "
                        "**Pairwise DP** tab.")
            left, right = st.columns([2, 3])
            with left:
                lattice_view("exact_lattice")
            with right:
                st.markdown("**The optimal path, one column per move**")
                st.dataframe(moves_table(r), height=330, width="stretch")
            with st.expander("How the optimal alignment sits in each pairwise DP matrix", expanded=True):
                plane_view("exact_plane", ["Exact DP"])

    CL = "Carrillo-Lipman"
    if CL in results:
        with tabs[CL]:
            r = results[CL]; d = r.details
            slack = d["upper_bound"] - d["lower_bound"]
            st.markdown("#### Step 1 · Bound the optimum from both sides")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Upper bound U", f"{d['upper_bound']:g}", "sum of pairwise optima",
                      delta_color="off", delta_arrow="off")
            c2.metric("Lower bound L", f"{d['lower_bound']:g}", "best heuristic alignment",
                      delta_color="off", delta_arrow="off")
            c3.metric("Slack U − L", f"{slack:g}")
            c4.metric("Optimal SP score", f"{r.sp_score:g}")
            st.markdown("No pair can do better inside an MSA than on its own, so the optimum is at "
                        "most U. Any alignment we already have gives L. The optimal MSA can therefore "
                        f"lose at most **{slack:g}** in total relative to the pairwise optima, and so "
                        "at most that much on any single pair.")

            st.markdown("#### Step 2 · Keep only cells every pair allows")
            st.markdown("For each pair, a cell of its DP matrix stays if the best pairwise alignment "
                        "*through that cell* scores at least `opt(i, j) − (U − L)`. A lattice cell is "
                        "expanded only if all of its pairwise projections stay.")
            plane_view("cl_plane", [CL], threshold_of=d["thresholds"])

            st.markdown("#### Step 3 · Run the exact DP inside the region")
            frac = d["cells_visited"] / d["cells_total"]
            left, right = st.columns([2, 3])
            with left:
                st.metric("Lattice cells expanded", f"{d['cells_visited']:,}",
                          f"{frac:.2%} of {d['cells_total']:,}", delta_color="off", delta_arrow="off")
                st.progress(min(1.0, frac))
                lattice_view("cl_lattice")
            with right:
                st.markdown("**The optimal path, one column per move**")
                st.dataframe(moves_table(r), height=330, width="stretch")

    if reference is not None:
        with tabs["Reference"]:
            aln([row.upper() for row in reference],
                caption=f"SP score of the reference under this scoring: "
                        f"{scoring.sp_score(reference):g}. A reference can score below the SP "
                        "optimum: the SP objective is a model, not the truth.")
            if results:
                with st.expander("Where each method's alignment departs from the reference"):
                    i, j = pair_picker("ref_pair")
                    F, B = forward_backward(seqs[i], seqs[j], scoring)
                    paths = {n: viz.projected_path(res.rows[i], res.rows[j])
                             for n, res in results.items()}
                    ys, xs = viz.projected_path(reference[i], reference[j])
                    show(viz.fig_pair_plane(F + B, list(zip(ys, xs)), paths, names[i], names[j],
                                            opt_label="reference"))
                    st.caption("Here the dashed line is the reference alignment for this pair.")
