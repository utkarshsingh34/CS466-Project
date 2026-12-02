import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msa import ALGORITHMS, GAP, dna_scoring, run, simulate_family
from msa.provenance import gap_origins

S = dna_scoring()


def fams(k=4, n=8):
    for seed in range(n):
        yield simulate_family(k=k, length=10, sub_rate=0.25, indel_rate=0.3, seed=seed)[0]


@pytest.mark.parametrize("algo", list(ALGORITHMS))
def test_every_gap_has_one_origin(algo):
    for seqs in fams(k=3):
        r = run(algo, seqs, S)
        names = [f"s{i}" for i in range(3)]
        o = gap_origins(r, names)
        assert [len(x) for x in o] == [len(x) for x in r.rows]
        for row, orow in zip(r.rows, o):
            for ch, org in zip(row, orow):
                assert (org is None) == (ch != GAP)


def test_center_star_known_case():
    seqs = ["ACGT", "ACGGT", "AGT"]
    r = run("Center-star", seqs, S)
    names = ["a", "b", "c"]
    o = gap_origins(r, names)
    c = r.details["center"]
    for i, orow in enumerate(o):
        for col, org in enumerate(orow):
            if org is None:
                continue
            if r.rows[c][col] == GAP:
                assert org[0].startswith("column opened for ")
            else:
                assert org[0] == f"pairwise: {names[i]} vs center"


def test_center_star_opener_is_a_sequence_with_that_insertion():
    for seqs in fams(k=4):
        r = run("Center-star", seqs, S)
        names = list("abcd")
        c = r.details["center"]
        for col, ch in enumerate(r.rows[c]):
            if ch != GAP:
                continue
            key = gap_origins(r, names)[c][col][0]
            opener = names.index(key.removeprefix("column opened for "))
            assert r.rows[opener][col] != GAP


def test_progressive_merge_labels_in_range():
    for seqs in fams(k=4):
        r = run("Progressive (UPGMA)", seqs, S)
        keys = {org[0] for orow in gap_origins(r, list("abcd")) for org in orow if org}
        assert keys <= {f"merge {t}" for t in range(1, 4)}


def test_two_sequences_and_no_gaps():
    for algo in ALGORITHMS:
        assert gap_origins(run(algo, ["ACGT", "ACGT"], S), ["x", "y"]) == [[None] * 4, [None] * 4]


def test_exact_tooltip_names_advancing():
    r = run("Exact DP", ["ACGT", "AGT"], S)
    o = gap_origins(r, ["x", "y"])
    col = r.rows[1].index(GAP)
    assert o[1][col] == ("lattice move", f"Column {col + 1}: x advance; y gap")


def test_unknown_algorithm():
    r = run("Exact DP", ["ACGT", "AGT"], S)
    r.algorithm = "Nope"
    with pytest.raises(ValueError):
        gap_origins(r, ["x", "y"])
