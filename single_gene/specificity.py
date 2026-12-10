"""Is the knocked-down gene lowered because of its own knockdown?

For every knockdown scored on the K562 pseudobulk baseline, the knocked-down gene g is counted in
two sets of complete draws: those of its own knockdown, and those of every other knockdown of the
same baseline in whose record g is watched. Listed down = "down" in draw["watch"][g]["named"], as
in score_knockdowns.py. The two groups (prompt shows g, prompt does not) are compared with the
two-sided Mann-Whitney test over knockdowns, on three numbers per knockdown: the own fraction (the
read-out of the paper), the fraction under the other knockdowns, and their difference. A knockdown
counts as specific when g is listed down in most of its own complete draws and in at most half of
the complete draws of the other knockdowns. This control was not fixed in advance.

Reads the stored answers and out/knockdown_scores.csv, so score_knockdowns.py must have run first.
No GPU and no model.
Writes out/knockdown_specificity.csv and out/knockdown_specificity.json.

Run: python single_gene/specificity.py
"""
import csv
import json
import os

from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
rows = [r for r in csv.DictReader(open(os.path.join(OUT, "knockdown_scores.csv")))
        if r["baseline"] == "K562 pseudobulk"]
recs = {(r["folder"], r["tag"]): json.load(open(os.path.join(ROOT, "results", r["folder"], r["tag"] + ".json")))
        for r in rows}


def down(d, g):
    return "down" in (d["watch"][g]["named"] or "")


table = []
skipped = []
for r in rows:
    g = r["gene"]
    if not r["rank"]:  # GBA1: not on the K562 gene list, not scored
        continue
    own = [d for d in recs[(r["folder"], r["tag"])]["draws"] if d["finished"]]
    own_dn = sum(1 for d in own if g in d["watch"] and down(d, g))
    if len(own) != int(r["complete"]) or own_dn != int(r["target_down"]):
        raise SystemExit("%s: own counts differ from knockdown_scores.csv" % g)
    if not own:  # no complete draw of its own: no own fraction to compare (RPL5)
        skipped.append(g)
        continue
    n = k = kds = kds_most = 0
    for key, rec in recs.items():
        if key == (r["folder"], r["tag"]):
            continue
        w = [d for d in rec["draws"] if d["finished"] and g in d["watch"]]
        if not w:
            continue
        h = sum(1 for d in w if down(d, g))
        n, k, kds = n + len(w), k + h, kds + 1
        kds_most += 2 * h > len(w)
    if not n:  # watched in no other knockdown of this baseline: nothing to compare against
        skipped.append(g)
        continue
    fo, fx = own_dn / len(own), k / n
    table.append({"gene": g, "shown": r["shown"] == "True", "rank": int(r["rank"]),
                  "no_counts": r["no_counts"] == "True",
                  "own_complete": len(own), "own_down": own_dn, "own_fraction": round(fo, 4),
                  "other_knockdowns": kds, "other_complete": n, "other_down": k,
                  "other_fraction": round(fx, 4), "difference": round(fo - fx, 4),
                  "other_knockdowns_most_down": kds_most,
                  "specific": fo > 0.5 and fx <= 0.5})
table.sort(key=lambda t: (not t["shown"], t["rank"]))
with open(os.path.join(OUT, "knockdown_specificity.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
summary = {"_about": __doc__.split("\n\n")[0], "knockdowns": len(table), "left_out": sorted(skipped), "tests": {}}
for col in ("own_fraction", "other_fraction", "difference"):
    a = [t[col] for t in table if t["shown"]]
    b = [t[col] for t in table if not t["shown"]]
    summary["tests"][col] = {"shown": a, "not_shown": b,
                             "mann_whitney_two_sided_p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}
summary["specific"] = {"shown": [t["gene"] for t in table if t["shown"] and t["specific"]],
                       "not_shown": [t["gene"] for t in table if not t["shown"] and t["specific"]]}
summary["shown_down_in_most_own_draws"] = [t["gene"] for t in table if t["shown"] and t["own_fraction"] > 0.5]
# genes with no counts in the baseline: their rank only follows the tie rule, so they carry no rank
summary["no_counts"] = [t["gene"] for t in table if t["no_counts"]]
json.dump(summary, open(os.path.join(OUT, "knockdown_specificity.json"), "w"), indent=1)
for t in table:
    print("%-8s %-5s rank %6d own %2d/%-2d others %3d/%-3d over %2d knockdowns (%d with most down) %s" % (
        t["gene"], "shown" if t["shown"] else "-", t["rank"], t["own_down"], t["own_complete"], t["other_down"],
        t["other_complete"], t["other_knockdowns"], t["other_knockdowns_most_down"], "SPECIFIC" if t["specific"] else ""))
for col, s in summary["tests"].items():
    print("%-15s Mann-Whitney p %.4f" % (col, s["mann_whitney_two_sided_p"]))
print("specific:", summary["specific"])
