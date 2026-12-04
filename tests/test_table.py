"""The table route: export, score-csv and the data-set average. Standard library only.

    python tests/test_table.py
"""
import atexit
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from cgread import table  # noqa: E402

truth = json.load(open(os.path.join(HERE, "benchmark", "ground_truth.json")))
PAIRS = table.pairs(truth)
tmp = tempfile.mkdtemp()
atexit.register(shutil.rmtree, tmp, True)


def write(name, header, rows):
    path = os.path.join(tmp, name)
    with open(path, "w") as fh:
        fh.write(header + "\n" + "".join(",".join(map(str, r)) + "\n" for r in rows))
    return path


def test_oracle_with_change():
    """A model that knows every direction and predicts no change where none was measured."""
    sign = {"up": 1.0, "down": -1.0, "none": 0.0}
    path = write("oracle.csv", "question,gene,change", [(q, g, sign[e]) for q, g, e in PAIRS])
    rows, tot = table.score(table.load(path), truth)
    assert tot["agrees"] == tot["pairs"] == len(PAIRS), tot


def test_none_below():
    """A small change counts as none only when --none-below says so."""
    q, g, e = next(p for p in PAIRS if p[2] == "none")
    path = write("small.csv", "question,gene,change", [(q, g, 0.03)])
    assert table.score(table.load(path), truth)[1]["agrees"] == 0
    assert table.score(table.load(path, none_below=0.05), truth)[1]["agrees"] == 1


def test_counts_both_ways():
    """Counts are not added: a gene listed up and down equally often has no direction."""
    q, g, e = next(p for p in PAIRS if p[2] == "up")
    path = write("both.csv", "question,gene,up,down,n", [(q, g, 3, 3, 4)])
    rows, tot = table.score(table.load(path), truth)
    assert rows[0]["call"] == "both ways" and tot["agrees"] == 0


def test_duplicate_row():
    q, g, e = PAIRS[0]
    path = write("dup.csv", "question,gene,up,down,n", [(q, g, 1, 0, 1), (q, g, 0, 1, 1)])
    try:
        table.load(path)
    except SystemExit:
        return
    raise AssertionError("a pair given twice was accepted")


def test_our_table():
    """Our own answers in table form, beside the data-set average."""
    ours = table.load(os.path.join(HERE, "benchmark", "cellgemma_answers.csv"))
    ref = table.load_reference(os.path.join(HERE, "benchmark", "dataset_average.csv"))
    rows, tot = table.score(ours, truth, ref)
    assert (tot["agrees"], tot["pairs"], tot["ref_agrees"], tot["ref_scored"]) == (11, 20, 8, 19), tot


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
