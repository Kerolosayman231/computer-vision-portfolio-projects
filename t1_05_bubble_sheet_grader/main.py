"""Bubble-sheet grader.

    python main.py template                           # data/sheet.png - print on A4
    python main.py grade photos/*.jpg --key ABCDE...  # scores + item analysis -> outputs/
    python main.py evaluate                           # 20 simulated students, known answers
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from omr.grader import annotate, grade_photo, item_analysis, score
from omr.synth import fill_sheet, photograph
from omr.template import OPTIONS, Layout, render

OUT = Path("outputs")


def write_reports(names, results, key):
    OUT.mkdir(exist_ok=True)
    with open(OUT / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "score", "out_of", "needs_review"])
        for n, r in zip(names, results):
            w.writerow([n, score(r.answers, key), len(key), " ".join(str(q + 1) for q in r.flags)])
    items = item_analysis([r.answers for r in results], key)
    with open(OUT / "item_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    return items


def cmd_template(a):
    Path("data").mkdir(exist_ok=True)
    cv2.imwrite("data/sheet.png", render(Layout(n_questions=a.questions)))
    print("data/sheet.png (print at 100% on A4)")


def cmd_grade(a):
    layout = Layout(n_questions=len(a.key))
    results, names = [], []
    for p in a.photos:
        r = grade_photo(cv2.imread(p), layout)
        results.append(r)
        names.append(Path(p).name)
        OUT.mkdir(exist_ok=True)
        cv2.imwrite(str(OUT / f"graded_{Path(p).stem}.jpg"), annotate(r, a.key, layout))
        print(f"{Path(p).name}: {score(r.answers, a.key)}/{len(a.key)}  review: {[q + 1 for q in r.flags]}")
    write_reports(names, results, a.key)


def cmd_evaluate(a):
    rng = np.random.default_rng(0)
    layout = Layout()
    key = "".join(OPTIONS[i] for i in rng.integers(0, 5, layout.n_questions))
    difficulty = rng.uniform(0.2, 0.95, layout.n_questions)       # chance a typical student is right
    stats = {"bubbles": 0, "correct_reads": 0, "flag_expected": 0, "flag_caught": 0, "false_flags": 0}
    results, names = [], []
    for s in range(a.n):
        ability = rng.uniform(-0.25, 0.25)
        truth = []
        for q in range(layout.n_questions):
            if rng.random() < 0.03:
                truth.append("")                                  # left blank
            elif rng.random() < np.clip(difficulty[q] + ability, 0.05, 0.98):
                truth.append(key[q])
            else:
                truth.append(OPTIONS[(OPTIONS.index(key[q]) + rng.integers(1, 5)) % 5])
        faint = set(rng.choice(layout.n_questions, 1, replace=False).tolist())
        double = set(rng.choice(sorted(set(range(layout.n_questions)) - faint), 1, replace=False).tolist())
        photo = photograph(fill_sheet(truth, layout, rng, faint=faint, double=double), rng)
        r = grade_photo(photo, layout)
        results.append(r)
        names.append(f"student_{s + 1:02d}")
        for q in range(layout.n_questions):
            expected = "AMBIGUOUS" if q in faint else "MULTIPLE" if q in double else (truth[q] or "BLANK")
            stats["bubbles"] += 1
            stats["correct_reads"] += r.answers[q] == expected
            if q in faint or q in double:
                stats["flag_expected"] += 1
                stats["flag_caught"] += q in r.flags
            elif q in r.flags:
                stats["false_flags"] += 1
        if s == 0:
            OUT.mkdir(exist_ok=True)
            cv2.imwrite(str(OUT / "example_photo.jpg"), photo)
            cv2.imwrite(str(OUT / "example_graded.jpg"), annotate(r, key, layout))
    items = write_reports(names, results, key)
    res = {"sheets": a.n, "questions_read": stats["bubbles"],
           "read_accuracy": round(stats["correct_reads"] / stats["bubbles"], 4),
           "problem_marks_flagged": f"{stats['flag_caught']}/{stats['flag_expected']}",
           "false_flags": stats["false_flags"],
           "hardest_questions": sorted(items, key=lambda d: d["facility"])[:3]}
    (OUT / "evaluation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bubble-sheet exam grader")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("template"); p.add_argument("--questions", type=int, default=40); p.set_defaults(fn=cmd_template)
    p = sub.add_parser("grade"); p.add_argument("photos", nargs="+"); p.add_argument("--key", required=True); p.set_defaults(fn=cmd_grade)
    p = sub.add_parser("evaluate"); p.add_argument("--n", type=int, default=20); p.set_defaults(fn=cmd_evaluate)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
