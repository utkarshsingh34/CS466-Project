"""Benchmark the four MSA algorithms on synthetic families (and optional references).

Examples
--------
    python benchmark.py                       # default grids, DNA
    python benchmark.py --protein --repeats 5
    python benchmark.py --reference data/BB11001.fasta data/BB11002.fasta

Outputs go to results/: results.csv, runtime.png, quality.png, pruning.png.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time
from collections import defaultdict
from pathlib import Path

import msa
from msa import ALGORITHMS, EXACT, TooLarge
from msa.data import DNA, PROTEIN

# (k, length) grids. "small" is where exact methods are feasible.
SMALL = [(3, n) for n in (10, 20, 30, 40, 50, 80)] + [(4, n) for n in (8, 12, 16)] + [(5, 8)]
LARGE = [(k, n) for k in (4, 8, 16) for n in (50, 100, 200)]


def time_run(name, seqs, scoring, repeats):
    """Mean runtime over `repeats` runs; the result is from the last run."""
    times, res = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = msa.run(name, seqs, scoring)
        times.append(time.perf_counter() - t0)
    return res, statistics.mean(times)


def bench_synthetic(args, scoring, alphabet):
    rows = []
    for grid, algos in ((SMALL, list(ALGORITHMS)), (LARGE, sorted(ALGORITHMS.keys() - EXACT))):
        for k, length in grid:
            for seed in range(args.families):
                seqs, ref = msa.simulate_family(k, length, args.sub_rate, args.indel_rate,
                                                alphabet, seed=seed)
                optimum = None
                for name in algos:
                    try:
                        res, t = time_run(name, seqs, scoring, args.repeats)
                    except TooLarge:
                        continue
                    if name in EXACT:
                        optimum = res.sp_score
                    acc = msa.reference_scores(res.rows, ref)
                    rows.append({
                        "dataset": f"synthetic k={k} L={length} seed={seed}", "k": k,
                        "length": length, "algorithm": name, "runtime_s": t,
                        "sp_score": res.sp_score, "optimal_sp": optimum,
                        "SPS": acc["SPS"], "TC": acc["TC"],
                        "cells_visited": res.details.get("cells_visited"),
                        "cells_total": res.details.get("cells_total"),
                    })
                for r in rows:                       # fill in the optimum for heuristics
                    if r["dataset"].endswith(f"k={k} L={length} seed={seed}"):
                        r["optimal_sp"] = optimum
            print(f"done k={k} L={length}")
    return rows


def bench_reference(paths, scoring_for, repeats):
    rows = []
    for path in paths:
        names, ref = msa.read_fasta(path)
        seqs = msa.ungap(ref)
        scoring = scoring_for(seqs)
        for name in ALGORITHMS:
            try:
                res, t = time_run(name, seqs, scoring, repeats)
            except TooLarge:
                continue
            acc = msa.reference_scores(res.rows, ref)
            rows.append({"dataset": Path(path).stem, "k": len(seqs),
                         "length": max(map(len, seqs)), "algorithm": name, "runtime_s": t,
                         "sp_score": res.sp_score, "optimal_sp": None,
                         "SPS": acc["SPS"], "TC": acc["TC"],
                         "cells_visited": res.details.get("cells_visited"),
                         "cells_total": res.details.get("cells_total")})
        print(f"done {path}")
    return rows


def plots(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    synth = [r for r in rows if r["dataset"].startswith("synthetic")]
    colour = {name: f"C{i}" for i, name in enumerate(ALGORITHMS)}   # same colour in every panel

    def mean_by(rs, key, value):
        acc = defaultdict(list)
        for r in rs:
            if r[value] is not None:
                acc[r[key]].append(r[value])
        xs = sorted(acc)
        return xs, [statistics.mean(acc[x]) for x in xs]

    # runtime vs length, one panel per k
    ks = sorted({r["k"] for r in synth})
    fig, axes = plt.subplots(1, len(ks), figsize=(4 * len(ks), 3.6), sharey=True)
    for ax, k in zip(axes, ks):
        for name in ALGORITHMS:
            xs, ys = mean_by([r for r in synth if r["k"] == k and r["algorithm"] == name],
                             "length", "runtime_s")
            if xs:
                ax.plot(xs, ys, marker="o", label=name, color=colour[name])
        ax.set(title=f"k = {k}", xlabel="sequence length", yscale="log")
    axes[0].set_ylabel("mean runtime (s)")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "runtime.png", dpi=150); plt.close(fig)

    # heuristic SP score as a gap below the optimum
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name in sorted(ALGORITHMS.keys() - EXACT):
        rs = [dict(r, gap=r["optimal_sp"] - r["sp_score"]) for r in synth
              if r["algorithm"] == name and r["optimal_sp"] is not None and r["k"] == 3]
        xs, ys = mean_by(rs, "length", "gap")
        ax.plot(xs, ys, marker="o", label=name, color=colour[name])
    ax.set(xlabel="sequence length (k = 3)", ylabel="optimal SP - heuristic SP (mean)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "quality.png", dpi=150); plt.close(fig)

    # fraction of the DP lattice Carrillo-Lipman visits
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for k in ks:
        rs = [dict(r, frac=r["cells_visited"] / r["cells_total"]) for r in synth
              if r["algorithm"] == "Carrillo-Lipman" and r["k"] == k]
        xs, ys = mean_by(rs, "length", "frac")
        if xs:
            ax.plot(xs, ys, marker="o", label=f"k = {k}")
    ax.set(xlabel="sequence length", ylabel="fraction of cells visited", yscale="log")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "pruning.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--protein", action="store_true", help="protein families + BLOSUM62")
    ap.add_argument("--sub-rate", type=float, default=0.15)
    ap.add_argument("--indel-rate", type=float, default=0.05)
    ap.add_argument("--families", type=int, default=5, help="random families per grid point")
    ap.add_argument("--repeats", type=int, default=3, help="timing repeats per run")
    ap.add_argument("--reference", nargs="*", default=[],
                    help="aligned FASTA files used as reference alignments (e.g. BAliBASE)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    scoring = msa.blosum62_scoring() if args.protein else msa.dna_scoring()
    rows = bench_synthetic(args, scoring, PROTEIN if args.protein else DNA)
    rows += bench_reference(args.reference, msa.guess_scoring, args.repeats)

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    plots(rows, out)
    print(f"wrote {len(rows)} rows to {out}/results.csv and plots to {out}/")


if __name__ == "__main__":
    main()
