# Viewer-first redesign — short design (approved 2026-12-02)

## Intent
Make the app feel like a plain MSA viewer: load sequences, click one button, see
the alignments. The algorithm walkthroughs stay available but out of the way.

## Decided by the user
- Main page: input + one "Generate visualization" button + the alignments.
- All four algorithms shown stacked, each with its SP score and gap to optimum.
- Step-by-step views, comparison table, heatmaps and lattice plots are hidden behind a
  collapsed "Show how it was built" control, not deleted.

## Calls made by Claude (approved with the design)
- Sidebar removed; input (paste / upload / synthetic) and scoring move to the top of the page.
- Removed controls: algorithm checkboxes (all four always run; exact methods that exceed
  their budget show a one-line "skipped: too large" note), colouring-mode menu, block-width
  slider (fixed 60, residue colours).
- Nothing runs until the button is clicked. Results persist across reruns; if the input
  changes after generating, a note says "click Generate to update" and the last results stay.

## Approaches
1. Button + session_state holding the last run and an input signature (chosen).
2. st.form around inputs — rejected: upload/radio inside forms behave awkwardly and the
   step-by-step sliders would still rerun the script without stored results.

## Non-goals
No change to algorithms, provenance or the block renderer.
