import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omr.grader import decide, grade_photo, item_analysis, score  # noqa: E402
from omr.synth import fill_sheet, photograph  # noqa: E402


def test_reads_a_tilted_unevenly_lit_photo():
    rng = np.random.default_rng(7)
    ans = ["ABCDE"[i] for i in rng.integers(0, 5, 40)]
    ans[3] = ""
    r = grade_photo(photograph(fill_sheet(ans, rng=rng, faint={10}, double={20}), rng))
    exp = list(ans)
    exp[3], exp[10], exp[20] = "BLANK", "AMBIGUOUS", "MULTIPLE"
    assert r.answers == exp
    assert r.flags == [10, 20]
    assert r.bubbles_found >= 190


def test_decision_rules():
    assert decide(np.array([0.9, 0.05, 0.0, 0.0, 0.1])) == "A"
    assert decide(np.array([0.9, 0.8, 0.0, 0.0, 0.1])) == "MULTIPLE"
    assert decide(np.array([0.4, 0.05, 0.0, 0.0, 0.1])) == "AMBIGUOUS"
    assert decide(np.array([0.05, 0.05, 0.0, 0.0, 0.1])) == "BLANK"


def test_scores_and_item_analysis():
    key = "AB"
    sheets = [["A", "B"], ["A", "C"], ["C", "C"], ["A", "B"]]
    assert [score(s, key) for s in sheets] == [2, 1, 0, 2]
    items = item_analysis(sheets, key)
    assert items[0]["facility"] == 0.75 and items[1]["facility"] == 0.5
