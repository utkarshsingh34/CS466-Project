"""Two extra sweeps on synthetic DNA families, all four methods per family.

divergence  fixed (k, length), substitution rate 0.05-0.35, indel rate 0.05
            -> results/divergence.csv (columns of results.csv plus `sub_rate`)
count       fixed length 10, k = 2..7 sequences; exact methods report TooLarge
            past their work budget -> results/seqcount.csv (adds `status`)

    python sweeps.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import msa
from msa import ALGORITHMS, EXACT, TooLarge
from msa.data import DNA
from benchmark import time_run

RATES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
SHAPES = [(3, 40), (4, 16)]


COUNTS, COUNT_LENGTH = [2, 3, 4, 5, 6, 7], 10


def write(rows, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def count_sweep(families, repeats, scoring):
    rows = []
    for k in COUNTS:
        for seed in range(families):
            seqs, ref = msa.simulate_family(k, COUNT_LENGTH, 0.15, 0.05, DNA, seed=seed)
            for name in ALGORITHMS:
                row = {"k": k, "length": COUNT_LENGTH, "seed": seed, "algorithm": name}
                try:
                    res, t = time_run(name, seqs, scoring, repeats)
                except TooLarge:
                    rows.append(dict(row, status="too large", runtime_s=None, sp_score=None,
                                     cells_visited=None, cells_total=None))
                    continue
                rows.append(dict(row, status="ok", runtime_s=t, sp_score=res.sp_score,
                                 cells_visited=res.details.get("cells_visited"),
                                 cells_total=res.details.get("cells_total")))
        print(f"done count k={k}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--indel-rate", type=float, default=0.05)
    args = ap.parse_args()

    scoring = msa.dna_scoring()
    write(count_sweep(5, args.repeats, scoring), "results/seqcount.csv")
    rows = []
    for k, length in SHAPES:
        for rate in RATES:
            for seed in range(args.families):
                seqs, ref = msa.simulate_family(k, length, rate, args.indel_rate, DNA, seed=seed)
                runs, optimum = [], None
                for name in ALGORITHMS:
                    try:
                        res, t = time_run(name, seqs, scoring, args.repeats)
                    except TooLarge:
                        continue
                    if name in EXACT:
                        optimum = res.sp_score
                    acc = msa.reference_scores(res.rows, ref)
                    runs.append({
                        "dataset": f"synthetic k={k} L={length} sub={rate} seed={seed}",
                        "k": k, "length": length, "sub_rate": rate, "algorithm": name,
                        "runtime_s": t, "sp_score": res.sp_score,
                        "SPS": acc["SPS"], "TC": acc["TC"],
                        "cells_visited": res.details.get("cells_visited"),
                        "cells_total": res.details.get("cells_total"),
                    })
                for r in runs:
                    r["optimal_sp"] = optimum
                rows += runs
            print(f"done k={k} L={length} sub={rate}")

    write(rows, "results/divergence.csv")


if __name__ == "__main__":
    main()
