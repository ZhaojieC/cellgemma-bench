"""Score any model on the benchmark from a plain table. No GPU, no model, standard library only.

A table has one row per question and gene. `question` and `gene` name a pair of
benchmark/ground_truth.json. A model that samples its answer writes counts:

    question,gene,up,down,n
    IFNG on monocytes,CD163,0,4,4

where `up` and `down` count the answers that list (or predict) the gene going up or down and `n`
is the number of answers. One answer can list a gene both ways, so up + down can exceed n. A
model that gives one number per gene can write `change` instead; its sign is the direction, and
a change smaller in size than `none_below` counts as no change.

The reference is the data-set average: the change that CellGemma gives a gene its answer does not
list (Eq. 1 of the paper; the CellGemma report calls it the mean-shift baseline). It needs no
model at all. It always predicts some change, so it is scored only on pairs with a direction.

The score also gives the floor of a table that says "up" for every pair. With 13 of the 20 pairs
expected up, that constant already agrees in 13, so a model has to beat it as well.
"""

import csv

from . import read

COUNT_FIELDS = ("up", "down", "n")


def pairs(truth):
    """(question, gene, expected) for every pair of the ground truth, in its order."""
    return [(row["question"], g, row["expected"]) for row in truth["pairs"] for g in row["genes"]]


def tags_of(truth):
    """{(question, gene): the result tags of that pair}."""
    return {(row["question"], g): row["tags"] for row in truth["pairs"] for g in row["genes"]}


def export(results, truth):
    """Rows (question, gene, up, down, n, dataset_average) from stored CellGemma results.

    `results` is {tag: result}, as read.load gives for a folder. A pair is exported when one or
    more of its tags are present; its counts are over the complete draws of all of them. A result
    without a complete draw holds no answer and is left out."""
    rows = []
    tags = tags_of(truth)
    for q, g, _ in pairs(truth):
        have = [results[t] for t in tags[(q, g)] if t in results and results[t]["n_finished"]]
        if not have:
            continue
        r = read.read_gene(have, g)
        avg = {h["summary_over_finished_draws"]["watch"][g]["fallback"] for h in have}
        assert len(avg) == 1, ("the data-set average differs between the results of a pair", q, g, avg)
        rows.append({"question": q, "gene": g, "up": r["up"], "down": r["down"], "n": r["complete"],
                     "dataset_average": avg.pop()})
    return rows


def write(rows, path, fields=("question", "gene", "up", "down", "n", "dataset_average")):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6f" % v if isinstance(v, float) else v) for k, v in r.items()})


def load(path, none_below=0.0):
    """{(question, gene): (up, down, n)} from a table with counts or with a change column."""
    out = {}
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        cols = set(rd.fieldnames or ())
        if not {"question", "gene"} <= cols:
            raise SystemExit("%s: the table needs the columns question and gene" % path)
        counts = set(COUNT_FIELDS) <= cols
        if not counts and "change" not in cols:
            raise SystemExit("%s: give either up, down and n, or change" % path)
        for row in rd:
            key = (row["question"].strip(), row["gene"].strip().upper())
            if key in out:
                raise SystemExit("%s: %s / %s appears twice" % (path, key[0], key[1]))
            if counts:
                up, down, n = (int(row[k]) for k in COUNT_FIELDS)
            else:
                x = float(row["change"])
                up, down, n = int(x > none_below), int(x < -none_below), 1
            out[key] = (up, down, n)
    return out


def load_reference(path):
    """{(question, gene): change} from a table with the columns question, gene and change (or
    dataset_average, as `export` writes it)."""
    out = {}
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        col = "change" if "change" in (rd.fieldnames or ()) else "dataset_average"
        for row in rd:
            out[(row["question"].strip(), row["gene"].strip().upper())] = float(row[col])
    return out


def score(table, truth, reference=None):
    """Score a table and, where it has a value, the reference on the same pairs.

    Returns the per-pair rows and the totals. A pair the table leaves out is not scored."""
    rows, tot = [], {"pairs": 0, "agrees": 0, "directional": 0, "agrees_directional": 0,
                     "ref_scored": 0, "ref_agrees": 0, "up_agrees": 0, "up_agrees_directional": 0}
    for q, g, exp in pairs(truth):
        if (q, g) not in table:
            continue
        up, down, n = table[(q, g)]
        call = read.score(up, down, exp) if n else "no answer"
        ref = reference.get((q, g)) if reference else None
        if ref is None or exp == "none":
            rcall = "not scored"
        else:
            rcall = "agrees" if (ref > 0) == (exp == "up") and ref != 0 else "disagrees"
            tot["ref_scored"] += 1
            tot["ref_agrees"] += rcall == "agrees"
        tot["pairs"] += 1
        tot["agrees"] += call == "agrees"
        up_call = read.score(1, 0, exp)
        tot["up_agrees"] += up_call == "agrees"
        if exp != "none":
            tot["directional"] += 1
            tot["agrees_directional"] += call == "agrees"
            tot["up_agrees_directional"] += up_call == "agrees"
        rows.append({"question": q, "gene": g, "expected": exp, "up": up, "down": down, "n": n,
                     "call": call, "reference": ref, "reference_call": rcall})
    return rows, tot


def format_score(rows, tot, name="table"):
    lines = ["%-20s %-7s %-8s %6s %6s %6s  %-12s %10s  %s"
             % ("question", "gene", "expected", "up", "down", "n", "call", "average", "average call")]
    for r in rows:
        lines.append("%-20s %-7s %-8s %6d %6d %6d  %-12s %10s  %s" % (
            r["question"], r["gene"], r["expected"], r["up"], r["down"], r["n"], r["call"],
            "--" if r["reference"] is None else "%+.4f" % r["reference"], r["reference_call"]))
    lines.append("%s agrees in %d of %d pairs (%d of the %d with a direction)"
                 % (name, tot["agrees"], tot["pairs"], tot["agrees_directional"], tot["directional"]))
    lines.append('a table that always says "up" agrees in %d of %d pairs (%d of the %d with a direction)'
                 % (tot["up_agrees"], tot["pairs"], tot["up_agrees_directional"], tot["directional"]))
    if tot["ref_scored"]:
        lines.append("the data-set average agrees in %d of the %d pairs with a direction"
                     % (tot["ref_agrees"], tot["ref_scored"]))
    return "\n".join(lines)
