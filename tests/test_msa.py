import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import msa
from msa import ALGORITHMS, EXACT, blosum62_scoring, dna_scoring, run, simulate_family
from msa.pairwise import align_pair, align_profiles

DNA_S = dna_scoring()


def naive_nw(a, b, s):
    """Textbook O(nm) Needleman-Wunsch, as an independent reference."""
    H = np.zeros((len(a) + 1, len(b) + 1))
    H[:, 0] = s.gap * np.arange(len(a) + 1)
    H[0, :] = s.gap * np.arange(len(b) + 1)
    M = s.pair_matrix(a, b)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            H[i, j] = max(H[i-1, j-1] + M[i-1, j-1], H[i-1, j] + s.gap, H[i, j-1] + s.gap)
    return H[-1, -1]


def families(alphabet=msa.data.DNA, n=12, k=3, length=9):
    for seed in range(n):
        yield simulate_family(k=k, length=length, sub_rate=0.25, indel_rate=0.25,
                              alphabet=alphabet, seed=seed)[0]


def test_known_pairwise():
    score, ra, rb = align_pair("GATTACA", "GCATGCT", DNA_S)   # match 1, mismatch -1, gap -2
    assert score == -1
    assert ra.replace("-", "") == "GATTACA" and rb.replace("-", "") == "GCATGCT"


@pytest.mark.parametrize("scoring", [DNA_S, dna_scoring(2, -1, -1.5), blosum62_scoring()])
def test_pairwise_matches_naive(scoring):
    alphabet = msa.data.DNA if "DNA" in scoring.name else msa.data.PROTEIN
    for seqs in families(alphabet, k=2, length=15):
        score, ra, rb = align_pair(seqs[0], seqs[1], scoring)
        assert score == pytest.approx(naive_nw(seqs[0], seqs[1], scoring))
        assert scoring.sp_score([ra, rb]) == pytest.approx(score)


def test_sp_score_is_sum_of_induced_pairs():
    rows = ["AC-GT", "A-CGT", "ACCG-"]
    expected = 0
    for a, b in itertools.combinations(rows, 2):
        for x, y in zip(a, b):
            if x == "-" and y == "-":
                continue
            expected += DNA_S.gap if "-" in (x, y) else (1 if x == y else -1)
    assert DNA_S.sp_score(rows) == expected


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_output_is_a_valid_alignment(name):
    for seqs in families():
        rows = run(name, seqs, DNA_S).rows
        assert len({len(r) for r in rows}) == 1
        assert [r.replace("-", "") for r in rows] == seqs
        assert all(any(r[c] != "-" for r in rows) for c in range(len(rows[0])))


def test_exact_dp_with_two_sequences_is_needleman_wunsch():
    for seqs in families(k=2, length=12):
        assert run("Exact DP", seqs, DNA_S).sp_score == pytest.approx(align_pair(*seqs, DNA_S)[0])


@pytest.mark.parametrize("scoring,alphabet", [(DNA_S, msa.data.DNA),
                                              (blosum62_scoring(), msa.data.PROTEIN)])
def test_exact_methods_agree_and_bound_heuristics(scoring, alphabet):
    for seqs in families(alphabet):
        exact = run("Exact DP", seqs, scoring)
        cl = run("Carrillo-Lipman", seqs, scoring)
        assert exact.sp_score == pytest.approx(exact.details["score"])
        assert cl.sp_score == pytest.approx(exact.sp_score)
        assert cl.details["cells_visited"] <= exact.details["cells_visited"]
        assert cl.details["lower_bound"] <= exact.sp_score + 1e-9 <= cl.details["upper_bound"] + 1e-9
        for name in ALGORITHMS.keys() - EXACT:
            assert run(name, seqs, scoring).sp_score <= exact.sp_score + 1e-9


def test_four_sequences_exact():
    seqs = simulate_family(k=4, length=6, sub_rate=0.2, indel_rate=0.2, seed=3)[0]
    assert run("Carrillo-Lipman", seqs, DNA_S).sp_score == pytest.approx(
        run("Exact DP", seqs, DNA_S).sp_score)


def test_profile_alignment_of_single_rows_is_pairwise():
    score, rows = align_profiles(["GATTACA"], ["GCATGCT"], DNA_S)
    assert score == align_pair("GATTACA", "GCATGCT", DNA_S)[0]
    assert len(rows) == 2


def test_identical_sequences_align_without_gaps():
    seqs = ["ACGTACGT"] * 4
    for name in ALGORITHMS:
        assert run(name, seqs, DNA_S).rows == seqs


def test_reference_scores():
    seqs, ref = simulate_family(k=4, length=20, seed=1)
    assert msa.reference_scores(ref, ref) == {"SPS": 1.0, "TC": 1.0}
    # everything shifted apart: no reference pair recovered
    total = sum(map(len, seqs))
    rows, off = [], 0
    for s in seqs:
        rows.append("-" * off + s + "-" * (total - off - len(s)))
        off += len(s)
    assert msa.reference_scores(rows, ref) == {"SPS": 0.0, "TC": 0.0}


def test_too_large_is_reported():
    seqs = ["ACGT" * 30] * 5
    with pytest.raises(msa.TooLarge):
        run("Exact DP", seqs, DNA_S)


def test_no_floating_point_warnings_and_finite_scores():
    seqs = simulate_family(k=6, length=40, alphabet=msa.data.PROTEIN, seed=2)[0]
    with np.errstate(all="raise"):
        for name in ("Center-star", "Progressive (UPGMA)"):
            assert np.isfinite(run(name, seqs, blosum62_scoring()).sp_score)


def test_step_data_is_consistent():
    seqs = simulate_family(k=5, length=20, indel_rate=0.2, seed=4)[0]
    star = run("Center-star", seqs, DNA_S)
    last = star.details["stages"][-1]
    assert [last["rows"][last["members"].index(i)] for i in range(5)] == star.rows
    for stage in star.details["stages"]:
        assert [r.replace("-", "") for r in stage["rows"]] == [seqs[i] for i in stage["members"]]
    prog = run("Progressive (UPGMA)", seqs, DNA_S)
    for m in prog.details["merges"]:
        left = m["rows_merged"][:len(m["left"])]
        assert [r.replace("-", "") for r in left] == [seqs[i] for i in m["left"]]
    exact = run("Carrillo-Lipman", seqs[:3], DNA_S)
    assert len(exact.details["moves"]) == len(exact.rows[0])
