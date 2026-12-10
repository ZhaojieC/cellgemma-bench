"""The name test: does the gene's name in the prompt's gene lists drive the answer?

Same K562 pseudobulk baseline and same knockdown sentence as the plain knockdowns. Only the two
gene lists of the prompt are edited:

- for the 7 genes the prompt shows, the gene is taken out of both lists ("remove", tags
  n_<gene>_k562pb_noname);
- for the 14 genes it does not show, the gene is put at place 1000 of both lists ("add", tags
  n_<gene>_k562pb_name).

The reading was fixed before the run: if the shown genes keep being listed down once their name is
gone from the lists, the name is not what drives the answer; if they stop, it is.

Scoring rules: only draws the model ended itself count, and listed up and listed down are counted
separately and never added. The unedited counts are the K562 pseudobulk rows of
out/knockdown_scores.csv, so score_knockdowns.py must have run first.

Reads the stored answers only. No GPU and no model.
Writes out/nametest_scores.csv and out/nametest_summary.json.

Run: python single_gene/score_nametest.py
"""
import csv
import glob
import json
import os

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
DRAWS = os.path.join(ROOT, "results", "pass11")


def named(draw, gene):
    w = draw.get("watch", {})
    if gene not in w:
        raise SystemExit("%s not stored in a complete draw" % gene)
    return w[gene]["named"]


def unedited():
    rows = {}
    for r in csv.DictReader(open(os.path.join(OUT, "knockdown_scores.csv"))):
        if r["baseline"] != "K562 pseudobulk" or r["on_gene_list"] != "True":
            continue
        rows[r["gene"]] = {"rank": int(r["rank"]), "shown": r["shown"] == "True",
                           "draws": int(r["draws"]), "complete": int(r["complete"]),
                           "down": int(r["target_down"]), "up": int(r["target_up"]), "tag": r["tag"]}
    return rows


def main():
    base = unedited()
    table = []
    for f in sorted(glob.glob(os.path.join(DRAWS, "n_*_k562pb_*.json"))):
        r = json.load(open(f))
        e = r["prompt_edit"]
        g = e["knocked_down"]
        if g not in base:
            raise SystemExit("%s: no unedited knockdown of %s" % (r["tag"], g))
        b = base[g]
        if (e["mode"] == "remove") != b["shown"]:
            raise SystemExit("%s: edit %s does not fit shown=%s" % (r["tag"], e["mode"], b["shown"]))
        for line in ("source", "mean_global"):
            x = e[line]
            if e["mode"] == "remove" and x["in_edited_list"]:
                raise SystemExit("%s: %s still in the %s list" % (r["tag"], g, line))
            if e["mode"] == "add" and x["place_in_edited"] != 1000:
                raise SystemExit("%s: %s not at place 1000 of the %s list" % (r["tag"], g, line))
        ok = [d for d in r["draws"] if d["finished"]]
        nm = [named(d, g) for d in ok]
        row = {"gene": g, "rank": b["rank"], "shown": b["shown"], "edit": e["mode"], "tag": r["tag"],
               "draws_before": b["draws"], "complete_before": b["complete"],
               "down_before": b["down"], "up_before": b["up"],
               "draws_after": r["n_draws"], "complete_after": len(ok),
               "down_after": sum("down" in x for x in nm), "up_after": sum("up" in x for x in nm)}
        for k in ("before", "after"):
            c = row["complete_" + k]
            row["fraction_down_" + k] = round(row["down_" + k] / c, 3) if c else ""
        table.append(row)
    if not table:
        raise SystemExit("no name-test records in %s" % DRAWS)
    table.sort(key=lambda t: (not t["shown"], t["rank"]))
    cols = ["gene", "rank", "shown", "edit", "tag", "draws_before", "complete_before", "down_before", "up_before",
            "fraction_down_before", "draws_after", "complete_after", "down_after", "up_after", "fraction_down_after"]
    with open(os.path.join(OUT, "nametest_scores.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print("%-8s %6s %-6s %-7s %14s %14s" % ("gene", "rank", "shown", "edit", "before d/c (up)", "after d/c (up)"))
    for t in table:
        print("%-8s %6d %-6s %-7s %8d/%-2d (%d) %8d/%-2d (%d)" % (
            t["gene"], t["rank"], t["shown"], t["edit"], t["down_before"], t["complete_before"], t["up_before"],
            t["down_after"], t["complete_after"], t["up_after"]))

    summary = {"questions": len(table), "groups": {}}
    for shown in (True, False):
        sel = [t for t in table if t["shown"] is shown]
        g = {"questions": len(sel), "edit": "remove" if shown else "add"}
        for k in ("before", "after"):
            g["draws_" + k] = sum(t["draws_" + k] for t in sel)
            g["complete_" + k] = sum(t["complete_" + k] for t in sel)
            g["down_" + k] = sum(t["down_" + k] for t in sel)
            g["up_" + k] = sum(t["up_" + k] for t in sel)
            fr = [t["fraction_down_" + k] for t in sel if t["complete_" + k]]
            g["questions_with_complete_draw_" + k] = len(fr)
            g["questions_down_in_most_" + k] = sum(f > 0.5 for f in fr)
            g["questions_never_down_" + k] = sum(f == 0 for f in fr)
        fe = stats.fisher_exact([[g["down_before"], g["complete_before"] - g["down_before"]],
                                 [g["down_after"], g["complete_after"] - g["down_after"]]])
        g["fisher_pooled_draws_down_before_against_after_p"] = float(fe.pvalue)
        pairs = [(t["fraction_down_before"], t["fraction_down_after"]) for t in sel
                 if t["complete_before"] and t["complete_after"]]
        g["questions_paired"] = len(pairs)
        g["paired_lower_after"] = sum(a < b for b, a in pairs)
        g["paired_higher_after"] = sum(a > b for b, a in pairs)
        g["paired_equal"] = sum(a == b for b, a in pairs)
        diffs = [a - b for b, a in pairs if a != b]
        if diffs:
            g["wilcoxon_paired_p"] = float(stats.wilcoxon(diffs).pvalue)
        summary["groups"]["shown" if shown else "not shown"] = g
        print("\n%s (%s): %d questions" % ("shown" if shown else "not shown", g["edit"], len(sel)))
        for k in ("before", "after"):
            print("  %-6s %3d of %3d draws complete, gene listed down in %3d and up in %3d; down in most draws for "
                  "%d of %d questions, never for %d" % (
                      k, g["complete_" + k], g["draws_" + k], g["down_" + k], g["up_" + k],
                      g["questions_down_in_most_" + k], g["questions_with_complete_draw_" + k],
                      g["questions_never_down_" + k]))
        print("  pooled draws before against after, Fisher p = %.3g; per question lower %d, higher %d, equal %d%s" % (
            fe.pvalue, g["paired_lower_after"], g["paired_higher_after"], g["paired_equal"],
            ", Wilcoxon p = %.3g" % g["wilcoxon_paired_p"] if "wilcoxon_paired_p" in g else ""))
    with open(os.path.join(OUT, "nametest_summary.json"), "w") as fo:
        json.dump(summary, fo, indent=1)


if __name__ == "__main__":
    main()
