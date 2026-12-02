import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import viz


def test_wraps_into_blocks():
    out = viz.alignment_blocks_html(["a", "b"], ["A" * 130, "C" * 130], False, width=60)
    assert "   61 " in out and "  121 " in out
    assert "  181 " not in out


def test_exact_multiple_no_empty_block():
    out = viz.alignment_blocks_html(["a"], ["A" * 120], False, width=60)
    assert "  121 " not in out


def test_short_alignment_single_block():
    out = viz.alignment_blocks_html(["a"], ["ACGT"], False, width=60)
    assert "    1 " in out and "   61 " not in out


def test_gap_tooltip_and_legend():
    o = [[None, ("merge 1", "Inserted at merge 1: (a) + (b)"), None], [None] * 3]
    out = viz.alignment_blocks_html(["a", "b"], ["A-C", "AGC"], False, origins=o)
    assert 'title="Inserted at merge 1: (a) + (b)"' in out
    assert out.rindex("merge 1") > out.rindex("title=")
    assert viz.GAP_PALETTE[0] in out


def test_no_legend_without_gaps():
    out = viz.alignment_blocks_html(["a", "b"], ["ACGT", "ACGT"], False,
                                    origins=[[None] * 4, [None] * 4])
    assert "Gap sources" not in out


def test_names_escaped():
    out = viz.alignment_blocks_html(["<x&y>"], ["ACGT"], False)
    assert "&lt;x&amp;y&gt;" in out and "<x&y>" not in out


def test_palette_distinct_from_residues():
    assert len(set(viz.GAP_PALETTE)) == 8
    assert not set(viz.GAP_PALETTE) & set(viz.NUCLEOTIDE.values())
