"""Scoring schemes and the sum-of-pairs (SP) objective.

Convention used everywhere in this project:
  * residue vs residue  -> substitution matrix entry
  * residue vs gap      -> `gap` (linear gap penalty, a negative number)
  * gap vs gap          -> 0
With this convention the SP score of an MSA is the sum, over all pairs of rows,
of the score of the induced pairwise alignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GAP = "-"


@dataclass
class Scoring:
    name: str
    alphabet: str            # residues; the gap gets index len(alphabet)
    sub: np.ndarray          # (A, A) substitution scores
    gap: float               # score of residue-vs-gap (negative)
    wildcard: str            # residue used for unknown characters
    E: np.ndarray = field(init=False)      # (A+1, A+1) matrix extended with the gap
    _index: dict = field(init=False)

    def __post_init__(self):
        a = len(self.alphabet)
        self.E = np.zeros((a + 1, a + 1))
        self.E[:a, :a] = self.sub
        self.E[:a, a] = self.gap
        self.E[a, :a] = self.gap
        self._index = {c: i for i, c in enumerate(self.alphabet)}
        self._index[GAP] = a

    @property
    def gap_index(self) -> int:
        return len(self.alphabet)

    def encode(self, s: str) -> np.ndarray:
        """Map a (possibly gapped) string to integer codes."""
        w = self._index[self.wildcard]
        return np.array([self._index.get(c, w) for c in s.upper()], dtype=np.intp)

    def pair_matrix(self, a: str, b: str) -> np.ndarray:
        """Matrix M[i, j] = score(a[i], b[j])."""
        return self.E[np.ix_(self.encode(a), self.encode(b))]

    def column_counts(self, rows: list[str]) -> np.ndarray:
        """(L, A+1) matrix of symbol counts per alignment column."""
        codes = np.array([self.encode(r) for r in rows])        # (k, L)
        counts = np.zeros((codes.shape[1], len(self.alphabet) + 1))
        for row in codes:
            counts[np.arange(codes.shape[1]), row] += 1
        return counts

    def sp_columns(self, rows: list[str]) -> np.ndarray:
        """SP score of each column."""
        c = self.column_counts(rows)
        # all ordered pairs (including self pairs), minus self pairs, halved
        return (np.einsum("la,ab,lb->l", c, self.E, c)
                - np.einsum("la,a->l", c, np.diag(self.E))) / 2

    def sp_score(self, rows: list[str]) -> float:
        return float(self.sp_columns(rows).sum())


def dna_scoring(match: float = 1, mismatch: float = -1, gap: float = -2) -> Scoring:
    alphabet = "ACGTN"
    sub = np.full((5, 5), float(mismatch))
    np.fill_diagonal(sub, match)
    sub[4, :] = sub[:, 4] = mismatch          # N never counts as a match
    return Scoring(f"DNA ({match:g}/{mismatch:g}), gap {gap:g}", alphabet, sub, gap, "N")


def blosum62_scoring(gap: float = -4) -> Scoring:
    from Bio.Align import substitution_matrices

    m = substitution_matrices.load("BLOSUM62")
    alphabet = "ARNDCQEGHILKMFPSTWYVBZX"
    sub = np.array([[m[a][b] for b in alphabet] for a in alphabet], dtype=float)
    return Scoring(f"BLOSUM62, gap {gap:g}", alphabet, sub, gap, "X")


def guess_scoring(seqs: list[str]) -> Scoring:
    """DNA if every character is a nucleotide code, otherwise protein."""
    chars = set("".join(seqs).upper()) - {GAP}
    return dna_scoring() if chars <= set("ACGTUN") else blosum62_scoring()
