# Paper-style alignment view with gap provenance — design

## Intent
Show each MSA the way you would write it out by hand: wrapped into fixed-width
blocks, every sequence one line per block, with column numbers. Gaps are visually
distinct and each gap says *where it came from* (which algorithm step put it there).
This is what "interactive MSA" means for this project.

## Goals
- Wrapped block layout (default 60 columns per block, adjustable in the sidebar),
  name + start position on the left, end position on the right of each line.
- Gaps highlighted (coloured background), not plain dashes.
- Gap provenance per gap character, shown two ways: hover tooltip and a colour per
  source with a legend under the alignment.
  - Center-star: "from pairwise alignment of <seq> with the center" (gap the row
    itself needed) vs. "column opened for <seq> (once a gap, always a gap)".
  - Progressive: "inserted at merge t: (block A) + (block B)".
  - Exact DP / Carrillo-Lipman: no steps; tooltip gives the column's lattice move
    ("column c: <seqs> advance, <seqs> gap"), single gap colour.
- Used for every "Result" alignment in the step-by-step tabs.

## Non-goals
- No change to the algorithms' outputs or scores.
- Step-local views (2a/2b pairwise panels, merge blocks) keep the existing renderer.

## Anti-goals
- Provenance must be computed from data the algorithms already return; it must
  never disagree with the actual rows (every gap gets exactly one origin).

## Approaches
1. **Extend `alignment_html` with wrapping + per-cell origin labels (chosen).**
   One renderer, provenance computed by pure functions in a new `msa/provenance.py`
   from `details`. Testable without Streamlit.
2. Separate matplotlib figure per alignment — static, no hover; rejected.
3. Custom Streamlit component (JS) — click-to-trace interactivity but much more
   code and a build step; rejected for a course project.

## Calls made by Claude (correct if wrong)
- Both tooltip and colour legend (audience unspecified).
- Default block width 60, sidebar slider 20–120.
- Gap source palette: up to 8 distinct pastel colours; beyond that, colours repeat
  but the tooltip still names the source.
