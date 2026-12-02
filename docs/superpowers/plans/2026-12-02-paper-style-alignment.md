# Paper-Style Alignment View with Gap Provenance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render each final MSA wrapped into fixed-width blocks like a hand-written alignment, with gaps highlighted and each gap labelled with the algorithm step that created it.

**Architecture:** A new pure module `msa/provenance.py` computes, for a `Result`, a grid of gap origins the same shape as `rows`, using only `details` the algorithms already return. A new renderer `viz.alignment_blocks_html` draws wrapped blocks, colours gaps by origin, and adds hover tooltips plus a legend. `app.py` uses it for every "Result" alignment.

**Tech Stack:** Python 3.12, Streamlit, pytest (venv at `.venv`).

**Spec:** `docs/superpowers/specs/2026-12-02-paper-style-alignment-design.md`

## Global Constraints

- Algorithms' outputs and SP scores must not change; `tests/test_msa.py` stays green.
- Every gap character gets exactly one origin; every residue gets `None`.
- Default block width 60; sidebar slider range 20–120.
- Gap palette: 8 distinct pastel colours, reused cyclically beyond 8 sources; tooltip always names the source.
- Step-local views (center-star 2a/2b, progressive merge blocks, pairwise DP) keep using `alignment_html`.
- Run everything with `.venv/bin/python -m pytest`.

## Review Focus

- Two sequences only (center-star has one stage, progressive one merge) → labels still produced, no index errors.
- Identical sequences (no gaps at all) → legend omitted, renderer still wraps.
- Alignment width an exact multiple of block width, and width < block width → no empty trailing block.
- Sequence names of different lengths and HTML-special characters (`<`, `&`) in names → aligned and escaped.
- Protein input (BLOSUM62) → same provenance rules; residue colours unchanged.

---

### Task 1: Gap provenance module

**Files:**
- Create: `msa/provenance.py`
- Test: `tests/test_provenance.py`

**Interfaces:**
- Consumes: `msa.Result` (`algorithm`, `rows`, `details`); details keys — center-star: `center`, `order`, `to_center` (dict seq → `(center_row, other_row)`); progressive: `merges` (list of dicts with `left`, `right`, `rows_merged`); exact / Carrillo-Lipman: `moves` (list of 0/1 tuples, one per column).
- Produces:
  - `Origin = tuple[str, str]` — `(key, tooltip)`; `key` groups gaps for colour/legend, `tooltip` is per-cell text.
  - `gap_origins(result: Result, names: list[str]) -> list[list[Origin | None]]` — same shape as `result.rows`, final row order (original sequence index).
  - Raises `ValueError` for an unknown algorithm.

Labels (exact text):
- Center-star, gap in a column where the center has a residue (row s's own pairwise gap): key `"pairwise: {names[s]} vs center"`, tooltip `"Gap from the optimal pairwise alignment of {names[s]} with the center {names[c]}"`.
- Center-star, gap in a column where the center has a gap: opener = first sequence in `order` whose pairwise alignment inserts ≥ o+1 residues before that center position p (o = offset of the column inside that run of center gaps). key `"column opened for {names[opener]}"`, tooltip `"Column opened when {names[opener]} was added: once a gap, always a gap"`.
- Progressive, gap first introduced at merge t (1-based): key `"merge {t}"`, tooltip `"Inserted at merge {t}: ({left names}) + ({right names})"`.
- Exact DP / Carrillo-Lipman: key `"lattice move"`, tooltip `"Column {c+1}: {advancing names} advance; {gapped names} gap"`.

Progressive replay (the part the tests don't determine): keep `origins` per cluster as in `heuristics.progressive` (leaves start with all-`None` lists, cluster ids `k + step`, rebuilt by replaying `Z = details["linkage"]` in order alongside `merges`). At merge t, for each side, a merged column where every row of that side is `GAP` is newly inserted for that side → new origin for those cells; other columns consume the side's previous columns in order. Before a merge every block column holds ≥1 residue, so this is unambiguous.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_provenance.py  (same sys.path header as test_msa.py)
from msa import ALGORITHMS, dna_scoring, run, simulate_family, GAP
from msa.provenance import gap_origins

S = dna_scoring()

def fams(k=4, n=8):
    for seed in range(n):
        yield simulate_family(k=k, length=10, sub_rate=0.25, indel_rate=0.3, seed=seed)[0]

@pytest.mark.parametrize("algo", list(ALGORITHMS))
def test_every_gap_has_one_origin(algo):
    for seqs in fams(k=3):
        r = run(algo, seqs, S); names = [f"s{i}" for i in range(3)]
        o = gap_origins(r, names)
        assert [len(x) for x in o] == [len(x) for x in r.rows]
        for row, orow in zip(r.rows, o):
            for ch, org in zip(row, orow):
                assert (org is None) == (ch != GAP)

def test_center_star_known_case():
    seqs = ["ACGT", "ACGGT", "AGT"]          # center must be found by the algorithm
    r = run("Center-star", seqs, S); names = ["a", "b", "c"]
    o = gap_origins(r, names); c = r.details["center"]
    for i, (row, orow) in enumerate(zip(r.rows, o)):
        for col, org in enumerate(orow):
            if org is None: continue
            if r.rows[c][col] == GAP:
                assert org[0].startswith("column opened for ")
            else:
                assert org[0] == f"pairwise: {names[i]} vs center"

def test_progressive_merge_labels_in_range():
    for seqs in fams(k=4):
        r = run("Progressive (UPGMA)", seqs, S)
        keys = {org[0] for orow in gap_origins(r, list("abcd")) for org in orow if org}
        assert keys <= {f"merge {t}" for t in range(1, 4)}

def test_two_sequences_and_no_gaps():
    for algo in ALGORITHMS:
        assert gap_origins(run(algo, ["ACGT", "ACGT"], S), ["x", "y"]) == [[None]*4, [None]*4]

def test_exact_tooltip_names_advancing():
    r = run("Exact DP", ["ACGT", "AGT"], S)
    o = gap_origins(r, ["x", "y"])
    col = r.rows[1].index(GAP)
    assert o[1][col] == ("lattice move", f"Column {col+1}: x advance; y gap")
```

- [ ] **Step 2:** Run `.venv/bin/python -m pytest tests/test_provenance.py -v` — expect FAIL (`ModuleNotFoundError: msa.provenance`).
- [ ] **Step 3:** Implement `gap_origins` in `msa/provenance.py` with one private helper per algorithm family (`_center_star`, `_progressive`, `_lattice`), dispatching on `result.algorithm`.
- [ ] **Step 4:** Run `.venv/bin/python -m pytest -v` — expect all pass (old 19 + new).
- [ ] **Step 5:** Commit: `git add msa/provenance.py tests/test_provenance.py && git commit -m "feat: compute gap provenance for each MSA algorithm"`

---

### Task 2: Wrapped block renderer

**Files:**
- Modify: `viz.py` (add after `alignment_html`, ~line 95)
- Test: `tests/test_viz.py`

**Interfaces:**
- Consumes: `Origin` grid from Task 1 (or `None` for no provenance).
- Produces: `alignment_blocks_html(names: list[str], rows: list[str], protein: bool, origins: list[list[tuple[str, str] | None]] | None = None, width: int = 60, mode: str = "Residue colours", caption: str = "") -> str`, and constant `GAP_PALETTE: list[str]` (8 pastel hex colours, none equal to any `NUCLEOTIDE` value).

Layout per block (monospace, one `<div style="white-space:pre">` per line, as `alignment_html` does):
```
{name padded} {start:>5} {block residues}  {end}
```
`start`/`end` = 1-based residue positions of that row (count non-gaps); if the block has no residues for that row, show the previous end and leave `end` blank. After the sequence lines: the conservation and consensus tracks for that block's columns (reuse `column_stats`), then a blank spacer line. Gap cell: `background` = palette colour for its origin key (key → colour by first-appearance order, cyclic), `title="{tooltip}"` (escaped). Without origins, gaps use `NEW_GAP`. Below all blocks, if any origins exist, a legend: one swatch + key per distinct key in first-appearance order. `mode` behaves as in `alignment_html` for residues.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_viz.py
import viz

def test_wraps_into_blocks():
    out = viz.alignment_blocks_html(["a", "b"], ["A"*130, "C"*130], False, width=60)
    assert "   61 " in out and "  121 " in out             # blocks start at 61 and 121
    assert "  181 " not in out                               # no empty 4th block

def test_exact_multiple_no_empty_block():
    out = viz.alignment_blocks_html(["a"], ["A"*120], False, width=60)
    assert "  121 " not in out

def test_gap_tooltip_and_legend():
    o = [[None, ("merge 1", "Inserted at merge 1: (a) + (b)"), None], [None]*3]
    out = viz.alignment_blocks_html(["a", "b"], ["A-C", "AGC"], False, origins=o)
    assert 'title="Inserted at merge 1: (a) + (b)"' in out
    assert out.rindex("merge 1") > out.rindex('title=')                     # legend after blocks
    assert viz.GAP_PALETTE[0] in out

def test_names_escaped():
    out = viz.alignment_blocks_html(["<x&y>"], ["ACGT"], False)
    assert "&lt;x&amp;y&gt;" in out and "<x&y>" not in out
```

- [ ] **Step 2:** Run `.venv/bin/python -m pytest tests/test_viz.py -v` — expect FAIL (`AttributeError: alignment_blocks_html`).
- [ ] **Step 3:** Implement `GAP_PALETTE` and `alignment_blocks_html` in `viz.py`; reuse `residue_colour`, `column_stats`, and the `cell` styling logic (factor it to a module-level helper if needed rather than duplicating).
- [ ] **Step 4:** Run `.venv/bin/python -m pytest -v` — expect all pass.
- [ ] **Step 5:** Commit: `git add viz.py tests/test_viz.py && git commit -m "feat: wrapped block alignment renderer with gap provenance"`

---

### Task 3: Wire into the app

**Files:**
- Modify: `app.py` — sidebar Display section (~line 87), `aln` helper (~line 98), the four `#### Result` blocks (center-star, progressive, exact, Carrillo-Lipman), README "What the app shows".

**Interfaces:**
- Consumes: `gap_origins` (Task 1), `alignment_blocks_html` (Task 2).
- Produces: `aln_result(r: msa.Result, caption: str = "") -> None` in `app.py`.

- [ ] **Step 1:** In the sidebar Display section add `block_width = st.slider("Columns per block", 20, 120, 60, step=10)`.
- [ ] **Step 2:** Add `aln_result(r, caption)` that calls `html(viz.alignment_blocks_html(names, r.rows, protein, gap_origins(r, names), block_width, mode, caption))` plus `st.caption("Hover over a gap to see which step created it.")`.
- [ ] **Step 3:** Replace the `aln(r.rows, caption=...)` call under each of the four `#### Result` headings with `aln_result(r, caption=...)`, keeping existing caption text. Leave all other `aln` calls unchanged.
- [ ] **Step 4:** Add a bullet to README "What the app shows": "**Result alignments** are wrapped into blocks like a hand-written alignment; gaps are coloured by the step that created them (center-star: which sequence's pairwise alignment; progressive: which merge; exact methods: the lattice move), with a legend and hover tooltips."
- [ ] **Step 5:** Verify: `.venv/bin/python -m pytest -q` passes, then `.venv/bin/streamlit run app.py --server.headless true` starts with no traceback; load the default synthetic family (and once with BLOSUM62 protein input) and confirm each algorithm tab's Result shows wrapped blocks, coloured gaps, tooltips on hover, and a legend.
- [ ] **Step 6:** Commit: `git add app.py README.md && git commit -m "feat: show result alignments in paper-style blocks with gap sources"`
