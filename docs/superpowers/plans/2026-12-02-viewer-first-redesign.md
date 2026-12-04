# Viewer-First Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the app into a one-button MSA viewer: input at the top, "Generate visualization", all four alignments stacked, walkthroughs hidden behind a toggle.

**Architecture:** Only `app.py` changes. Inputs move from the sidebar to the page. A button runs all four algorithms and stores the run (inputs + results) in `st.session_state["run"]` with an input signature; every rerun renders from the stored run. The existing comparison table and step-by-step tabs render unchanged inside `if st.toggle("Show how it was built"):`.

**Tech Stack:** Streamlit (`streamlit.testing.v1.AppTest` for tests), pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-viewer-first-redesign-design.md`

## Global Constraints

- No changes to `msa/` or `viz.py`; existing 36 tests stay green.
- Button label exactly `Generate visualization`; toggle label exactly `Show how it was built`; stale note text exactly `Input changed — click Generate visualization to update.`
- Block width fixed at 60; colouring fixed at `"Residue colours"`.
- Algorithm order on the page: Exact DP, Carrillo-Lipman, Center-star, Progressive (UPGMA) (the `ALGORITHMS` dict order).
- Heading per algorithm: `{name} — SP {score:g}` plus ` (optimal)` for exact methods, ` ({d:g} below optimal)` for heuristics when an optimum is known.

## Review Focus

- Input too large for exact methods (e.g. synthetic k=8, length 60) → two "skipped" notes, heuristics still shown, headings omit "below optimal".
- Fewer than 2 sequences → info message, no button crash.
- Toggle on, then move a slider inside a tab → results still shown (no re-run needed).
- Uploaded aligned FASTA (reference) → Reference tab still appears inside the toggle.
- Protein input auto-selects BLOSUM62 as before.

---

### Task 1: Button-driven viewer page

**Files:**
- Modify: `app.py` (sidebar block ~lines 44–104, run block ~118–155, the step-by-step section start ~175)
- Test: `tests/test_app.py`

**Interfaces:**
- Produces in `app.py`: module globals `seqs, names, scoring, protein, reference, results, skipped, K, PAIRS, mode, block_width` — all set from `st.session_state["run"]` (a dict with exactly those keys except `K, PAIRS, mode, block_width`, plus `"sig"`) before any rendering, so the unchanged tab code keeps working.

Steps:

- [ ] **Step 1: Write failing tests** in `tests/test_app.py` (same `sys.path` header as other tests; `AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)`):

```python
def test_nothing_runs_before_click():
    at = new_app(); at.run()
    assert not at.exception
    assert [b.label for b in at.button] == ["Generate visualization"]
    assert not any("Gap sources" in m.value for m in at.markdown)

def test_click_shows_four_stacked_alignments():
    at = new_app(); at.run(); at.button[0].click().run()
    assert not at.exception
    views = [m.value for m in at.markdown if "Gap sources" in m.value]
    assert len(views) == 4
    heads = [m.value for m in at.markdown if " — SP " in m.value]
    assert [h.split(" — ")[0].strip("# ") for h in heads] == list(ALGORITHMS)

def test_results_survive_toggle_and_rerun():
    at = new_app(); at.run(); at.button[0].click().run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert sum("Gap sources" in m.value for m in at.markdown) >= 4
    assert at.tabs   # step-by-step tabs rendered

def test_stale_note_after_input_change():
    at = new_app(); at.run(); at.button[0].click().run()
    at.text_area[0].set_value(">a\nACGT\n>b\nAGT\n").run()
    assert any("Input changed" in i.value for i in at.info)
    assert sum("Gap sources" in m.value for m in at.markdown) == 4

def test_too_few_sequences():
    at = new_app(); at.run()
    at.text_area[0].set_value(">a\nACGT\n").run()
    assert not at.exception and any("at least two" in i.value for i in at.info)
```

- [ ] **Step 2:** Run `.venv/bin/python -m pytest tests/test_app.py -q` — expect failures (no button / labels).
- [ ] **Step 3:** Restructure `app.py`:
  - Replace `with st.sidebar:` with page-level inputs: source radio horizontal, input widgets, then scoring in `st.columns`. Delete the "Algorithms" and "Display" sections; set `mode = "Residue colours"`, `block_width = 60`.
  - Signature: `sig = (tuple(names), tuple(seqs), scoring.name, scheme, <gap/match/mismatch values>)`; reference included via `reference is not None`.
  - `if st.button("Generate visualization", type="primary"):` run every algorithm in `ALGORITHMS` (TooLarge → `skipped`), store `st.session_state["run"]`.
  - No stored run → stop (after the `<2 sequences` check). Stored run with different sig → `st.info(stale note)`. Then rebind globals from the stored run.
  - Stacked view: for each name in `ALGORITHMS`: skipped → `st.caption(f"{name} skipped: {why}")`; else `st.markdown(f"#### {heading}")` + `aln_result(r)`.
  - Wrap the Comparison table and the whole "Step-by-step views" section (through the Reference tab) in `if st.toggle("Show how it was built"):` — a toggle, not `st.expander`, because the tabs already contain expanders and Streamlit forbids nesting them.
  - Remove the per-tab `#### Result` + `aln_result` calls (the stacked view replaces them).
- [ ] **Step 4:** Run `.venv/bin/python -m pytest -q` — expect all pass (36 + 5).
- [ ] **Step 5:** Commit `app.py tests/test_app.py` — `feat: one-button viewer page with stacked alignments`.

### Task 2: README

- [ ] **Step 1:** Update README "Quick start"/"What the app shows": main page = input + Generate button + four stacked alignments; step-by-step views listed under "Show how it was built".
- [ ] **Step 2:** `.venv/bin/python -m pytest -q` passes; commit `README.md` — `docs: describe viewer-first layout`.
