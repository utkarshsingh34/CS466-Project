# Interactive Multiple Sequence Alignment Visualizer

CS 466 final project — Harsha Venkatesh (harshav4) and Utkarsh Singh (utkarsh6).

Four ways of computing a multiple sequence alignment, run on the same input and
scored with the same sum-of-pairs (SP) objective, so their alignments, scores and
runtimes can be compared directly.

| Algorithm | Guarantee | Cost |
|---|---|---|
| Exact DP | SP-optimal | O(2^k · k² · ∏ nᵢ) time, ∏ nᵢ memory |
| Carrillo–Lipman | SP-optimal | same DP, restricted to cells that can lie on an optimal path |
| Center-star | heuristic | O(k² n²) |
| Progressive (UPGMA guide tree) | heuristic | O(k² n²) for distances + k−1 profile alignments |

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py          # interactive tool
python -m pytest              # correctness tests
python benchmark.py           # benchmark -> results/results.csv + plots
python sweeps.py              # sequence-count and divergence sweeps
```

## What the app shows

Paste, upload or simulate sequences, pick a scoring scheme and click **Generate
visualization**. All four methods run and their alignments are shown in a 2 × 2 grid,
each with its SP score, gap to the optimum and runtime (plus SPS / TC when a
reference alignment is available), under a runtime-and-quality table for all four (exact methods are skipped with
a note when the input is too large for them).

Each alignment is wrapped into blocks of 50 columns like a hand-written alignment, with
residue positions at both ends of every line and conservation and consensus rows under each
block. Gaps are coloured by the step that created them (center-star: which sequence's
pairwise alignment; progressive: which merge; exact methods: the lattice move), with a
legend. Hovering over any letter shows the sequence, residue number, column, and the
column's consensus and conservation; hovering over a gap also says which step created it.

Turn on **Show how it was built** for the comparison table and the step-by-step views:

* **Pairwise DP**: the Needleman-Wunsch table for any two sequences, filled one cell at a
  time with a slider; each cell shows its score, the arrows that achieve it, and the three
  candidates it was chosen from. The traceback is highlighted when the table is complete.
* **Center-star**: the pairwise score matrix with the center highlighted, then one step per
  added sequence showing its alignment to the center and the gap columns the merge opens.
* **Progressive**: the distance matrix, the UPGMA guide tree with the current merge in red,
  the two blocks being merged, the profile-profile DP with its traceback, and the merged block.
* **Exact DP / Carrillo-Lipman**: the optimal path as one lattice move per column, the
  bounds U and L, the Carrillo-Lipman region drawn on each pairwise DP matrix, and (for
  three sequences) every method's path through the 3-D lattice.

## Scoring

Linear gap penalty, one scheme per experiment:

* residue vs residue: substitution score (DNA match/mismatch, default +1/−1; or BLOSUM62)
* residue vs gap: gap penalty (default −2 for DNA, −4 for BLOSUM62)
* gap vs gap: 0

With gap–gap = 0, the SP score of an MSA equals the sum over all pairs of rows of
the score of the induced pairwise alignment. That identity is what makes the
Carrillo–Lipman bound valid. Every reported SP score is recomputed from the
output rows by `Scoring.sp_score`, independently of the algorithm that produced them.

## Layout

```
msa/scoring.py      scoring schemes, SP score
msa/pairwise.py     Needleman-Wunsch engine (sequences and profiles), forward/backward matrices
msa/heuristics.py   center-star, progressive (UPGMA)
msa/exact.py        exact k-dimensional DP, Carrillo-Lipman
msa/data.py         FASTA I/O, synthetic families, reference-based accuracy (SPS, TC)
app.py              Streamlit interface
viz.py              rendering helpers for the app (DP table, alignment view, figures)
benchmark.py        runtime / quality benchmarks and plots
tests/              pytest suite
```

## Method notes

**Pairwise / profile DP.** One Needleman–Wunsch routine handles both cases: it
aligns two lists of columns given a column-vs-column score matrix and a per-column
gap cost. For profiles the column score is the sum of scores over all cross pairs
of rows, so merging two blocks maximises the SP score between them.

**Center-star.** Center = sequence with the highest total optimal pairwise score.
Its pairwise alignments are merged with "once a gap, always a gap".

**Progressive.** Distance = 1 − fractional identity of the optimal pairwise
alignment; UPGMA tree from `scipy.cluster.hierarchy.linkage(method="average")`;
profiles merged bottom-up.

**Carrillo–Lipman.** Let opt(i,j) be the pairwise optimum, U = Σ opt(i,j), and L
the SP score of the better heuristic alignment. A lattice cell is expanded only if
for every pair the best pairwise alignment through its projection scores at least
opt(i,j) − (U − L). Reachable cells are processed in lexicographic order from a
heap, with scores in a dictionary, so untouched cells cost nothing.

**Budgets.** Exact DP and Carrillo–Lipman raise `TooLarge` instead of running for
minutes (`max_work` argument); the app and benchmark report them as skipped.

## Data

**Synthetic.** `msa.simulate_family(k, length, sub_rate, indel_rate, alphabet, seed)`
evolves k sequences independently from one random ancestor and returns the true
alignment. Residues from the same ancestral position share a column (uppercase);
inserted residues are lowercase and are ignored by the accuracy measures.

**BAliBASE.** Not bundled. Download the reference sets, convert the chosen
reference alignments to aligned FASTA (e.g. `Bio.AlignIO.convert(f, "msf", out, "fasta")`),
put them in `data/`, and run

```bash
python benchmark.py --reference data/BB11001.fasta data/BB11002.fasta
```

or upload one in the app: an aligned FASTA is used both as input (gaps stripped)
and as the reference.

`data/balibase/` holds the 20 families used in the report: the 10 smallest "BBS"
(core-trimmed) alignments from each of RV11 and RV12 in BAliBASE 3.0
(`BAliBASE_R1-5.tar.gz` from https://bigest-icube.fr/balibase/BalibaseDownload/),
converted from MSF to aligned FASTA with Biopython (`.` gaps written as `-`, nothing
else changed). Results: `results/balibase.csv`.

**Extra sweeps.** `python sweeps.py` writes `results/seqcount.csv` (k = 2..7 at length 10)
and `results/divergence.csv` (substitution rate 0.05-0.35 at k = 3, L = 40 and k = 4, L = 16).

**Accuracy measures.** SPS = fraction of residue pairs aligned in the reference
that the test alignment also aligns; TC = fraction of reference columns reproduced
exactly. Note: BAliBASE scores only annotated core blocks; this implementation
scores every reference column unless non-core residues are lowercased.

## Limitations

* Linear gap penalties only (no affine gaps); global alignment only.
* Exact methods are pure Python and practical for roughly 3 sequences of ≤ 100
  residues or 4–5 short ones; Carrillo–Lipman reaches further when sequences are similar.
* Synthetic families use a star phylogeny, which favours center-star relative to
  families with real tree structure.
* Ties between co-optimal alignments are broken arbitrarily, so two exact methods
  can return different alignments with the same SP score.
