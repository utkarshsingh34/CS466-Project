import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

from msa import ALGORITHMS


def new_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


def views(at):
    return [m.value for m in at.markdown if "Gap sources" in m.value]


def test_nothing_runs_before_click():
    at = new_app(); at.run()
    assert not at.exception
    assert [b.label for b in at.button] == ["Generate visualization"]
    assert not views(at)


def test_click_shows_four_stacked_alignments():
    at = new_app(); at.run(); at.button[0].click().run()
    assert not at.exception
    assert len(views(at)) == 4
    heads = [m.value.strip("# ") for m in at.markdown if m.value.startswith("#### ")]
    assert heads == list(ALGORITHMS)


def test_results_survive_toggle_and_rerun():
    at = new_app(); at.run(); at.button[0].click().run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert len(views(at)) >= 4
    assert at.tabs


def test_stale_note_after_input_change():
    at = new_app(); at.run(); at.button[0].click().run()
    at.text_area[0].set_value(">a\nACGT\n>b\nAGT\n").run()
    assert any("Input changed" in i.value for i in at.info)
    assert len(views(at)) == 4


def test_too_few_sequences():
    at = new_app(); at.run()
    at.text_area[0].set_value(">a\nACGT\n").run()
    assert not at.exception and any("at least two" in i.value for i in at.info)


def test_results_stay_when_input_drops_below_two():
    at = new_app(); at.run(); at.button[0].click().run()
    at.text_area[0].set_value(">a\nACGT\n").run()
    assert not at.exception
    assert any("at least two" in i.value for i in at.info)
    assert len(views(at)) == 4


def test_new_reference_marks_results_stale():
    at = new_app(); at.run()
    at.text_area[0].set_value(">a\nAC-GT\n>b\nACAGT\n").run()
    at.button[0].click().run()
    at.text_area[0].set_value(">a\nACG-T\n>b\nACAGT\n").run()      # same seqs, new reference
    assert any("Input changed" in i.value for i in at.info)


def test_four_methods_in_two_by_two_grid():
    at = new_app(); at.run(); at.button[0].click().run()
    cols = [c for c in at.columns if any("Gap sources" in m.value for m in c.markdown)]
    assert len(cols) == 4
    assert len(at.columns) >= 4


def test_runtime_and_quality_per_method():
    at = new_app(); at.run(); at.button[0].click().run()
    for col in [c for c in at.columns if any("Gap sources" in m.value for m in c.markdown)]:
        labels = [m.label for m in col.metric]
        assert labels[:3] == ["SP score", "Gap to optimum", "Runtime"]
        assert col.metric[2].value.endswith(" ms")
    assert at.dataframe, "comparison table should be on the main page"


def test_reference_accuracy_per_method():
    at = new_app(); at.run()
    at.text_area[0].set_value(">a\nAC-GT\n>b\nACAGT\n>c\nAC-GA\n").run()
    at.button[0].click().run()
    labels = {m.label for m in at.metric}
    assert {"SPS", "TC"} <= labels
