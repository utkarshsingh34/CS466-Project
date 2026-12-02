"""FASTA I/O, synthetic sequence families, and reference-based accuracy."""
from __future__ import annotations

import io
import itertools

import numpy as np

from .scoring import GAP

DNA = "ACGT"
PROTEIN = "ARNDCQEGHILKMFPSTWYV"


def read_fasta(source) -> tuple[list[str], list[str]]:
    """Read FASTA from a path, file handle, or string of FASTA text.

    Gaps are kept, so an aligned FASTA (e.g. a BAliBASE reference converted to
    FASTA) round-trips. Use `ungap` to get the raw sequences.
    """
    from Bio import SeqIO

    if isinstance(source, str) and source.lstrip().startswith(">"):
        source = io.StringIO(source)
    records = list(SeqIO.parse(source, "fasta"))
    return [r.id for r in records], [str(r.seq).replace(".", GAP) for r in records]


def write_fasta(path, names, rows):
    with open(path, "w") as f:
        for n, r in zip(names, rows):
            f.write(f">{n}\n{r}\n")


def ungap(rows: list[str]) -> list[str]:
    return [r.replace(GAP, "").upper() for r in rows]


def simulate_family(k=4, length=30, sub_rate=0.15, indel_rate=0.05, alphabet=DNA,
                    max_indel=3, seed=0):
    """Evolve k sequences independently from one random ancestor.

    At each ancestral position a sequence gets, independently:
      * an insertion of 1..max_indel random residues  (prob indel_rate / 2)
      * a deletion of the position                     (prob indel_rate / 2)
      * otherwise a substitution to a different residue (prob sub_rate)

    Returns (seqs, reference_rows). The reference is the true alignment:
    residues descended from the same ancestral position share a column and are
    UPPERCASE; inserted residues are lowercase (they have no true homolog and
    are ignored by `reference_scores`).
    """
    rng = np.random.default_rng(seed)
    letters = list(alphabet)
    root = rng.choice(letters, size=length)

    ins = [[[] for _ in range(length + 1)] for _ in range(k)]
    kept = [[GAP] * length for _ in range(k)]
    for s in range(k):
        for p, ch in enumerate(root):
            r = rng.random()
            if r < indel_rate / 2:
                n = int(rng.integers(1, max_indel + 1))
                ins[s][p] = [str(c).lower() for c in rng.choice(letters, size=n)]
            elif r < indel_rate:
                continue                                         # deleted
            if rng.random() < sub_rate:
                ch = rng.choice([c for c in letters if c != ch])
            kept[s][p] = str(ch)

    width = [max(len(ins[s][p]) for s in range(k)) for p in range(length + 1)]
    rows = []
    for s in range(k):
        parts = []
        for p in range(length + 1):
            parts.append("".join(ins[s][p]).ljust(width[p], GAP))
            if p < length:
                parts.append(kept[s][p])
        rows.append("".join(parts))
    # drop columns that are gaps in every sequence
    keep = [c for c in range(len(rows[0])) if any(r[c] != GAP for r in rows)]
    rows = ["".join(r[c] for c in keep) for r in rows]
    return ungap(rows), rows


def _residue_columns(row: str, core_only: bool):
    """For each column: index of the residue in the ungapped sequence, or -1."""
    out, n = [], 0
    for ch in row:
        if ch == GAP:
            out.append(-1)
        else:
            out.append(n if (ch.isupper() or not core_only) else -1)
            n += 1
    return out


def reference_scores(test_rows: list[str], ref_rows: list[str]) -> dict:
    """Accuracy of a test alignment against a reference alignment.

    SPS  fraction of residue pairs aligned in the reference that are also
         aligned in the test alignment (the BAliBASE "sum-of-pairs score").
    TC   fraction of reference columns reproduced exactly (the "column score").

    Rows must be in the same order. Lowercase residues in the reference are
    treated as unaligned and ignored.
    """
    if ungap(test_rows) != ungap(ref_rows):
        raise ValueError("test and reference contain different sequences")
    k = len(ref_rows)
    ref = [_residue_columns(r, core_only=True) for r in ref_rows]
    test = [_residue_columns(r, core_only=False) for r in test_rows]

    # column of each residue in the test alignment
    where = [{res: col for col, res in enumerate(t) if res >= 0} for t in test]

    pairs = hits = cols = col_hits = 0
    for c in range(len(ref_rows[0])):
        present = [(s, ref[s][c]) for s in range(k) if ref[s][c] >= 0]
        if len(present) < 2:
            continue
        cols += 1
        tcols = [where[s][res] for s, res in present]
        col_hits += len(set(tcols)) == 1
        for a, b in itertools.combinations(tcols, 2):
            pairs += 1
            hits += a == b
    return {"SPS": hits / pairs if pairs else float("nan"),
            "TC": col_hits / cols if cols else float("nan")}
