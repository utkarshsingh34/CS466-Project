"""Multiple sequence alignment: exact DP, Carrillo-Lipman, center-star, progressive."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .data import read_fasta, reference_scores, simulate_family, ungap, write_fasta
from .exact import TooLarge, carrillo_lipman, exact_dp
from .heuristics import center_star, progressive
from .pairwise import align_pair, align_profiles
from .scoring import GAP, Scoring, blosum62_scoring, dna_scoring, guess_scoring

ALGORITHMS = {
    "Exact DP": exact_dp,
    "Carrillo-Lipman": carrillo_lipman,
    "Center-star": center_star,
    "Progressive (UPGMA)": progressive,
}
EXACT = {"Exact DP", "Carrillo-Lipman"}


@dataclass
class Result:
    algorithm: str
    rows: list[str]
    sp_score: float
    runtime: float                 # seconds
    details: dict = field(default_factory=dict)


def run(algorithm: str, seqs: list[str], scoring: Scoring, **kwargs) -> Result:
    """Run one algorithm; the SP score is always recomputed from the output rows."""
    seqs = [s.upper() for s in seqs]
    t0 = time.perf_counter()
    rows, details = ALGORITHMS[algorithm](seqs, scoring, **kwargs)
    runtime = time.perf_counter() - t0
    return Result(algorithm, rows, scoring.sp_score(rows), runtime, details)
