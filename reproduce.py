"""Recompute the numbers of the paper from the stored answers. No GPU, no model: numpy only.

    python reproduce.py

results/pass3 ... pass7 hold every draw of every question of the paper, and results/gpu the
timing runs. The script prints the tables and then checks the headline numbers of the paper
against what it has just computed.
"""

import csv
import json
import os

import numpy as np

from cgread import read, table

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.join(HERE, "results", *p)
Q3, Q4, Q5, Q6, Q7, QG = (read.load(R(d)) for d in ("pass3", "pass4", "pass5", "pass6", "pass7", "gpu"))


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def completion(Q, title):
    print("\n%s" % title)
    print("  %-30s %8s %22s %8s %5s %8s" % ("question", "complete", "genes listed (range)", "repeated", "both", "overlap"))
    for tag, q in Q.items():
        f = read.complete(q)
        L = sorted(d["n_up"] + d["n_down"] for d in f)
        jj = q["summary_over_finished_draws"].get("jaccard_top25_up_between_draws", [])
        print("  %-30s %5d/%-2d %22s %8s %5s %8s" % (
            tag, len(f), q["n_draws"],
            "%d (%d-%d)" % (int(np.median(L)), L[0], L[-1]) if L else "--",
            int(np.median([d["n_repeated"] for d in f])) if f else "--",
            int(np.median([d["both_up_and_down"] for d in f])) if f else "--",
            "%.2f" % np.mean(jj) if jj else "--"))


def genes_table(Q, tags, genes, title):
    print("\n%s  (listed up / listed down / complete draws)" % title)
    print("  %-30s" % "question" + "".join("%12s" % g for g in genes))
    for t in tags:
        row = [read.read_gene(Q[t], g) for g in genes]
        print("  %-30s" % t + "".join("%12s" % ("%d/%d/%d" % (r["up"], r["down"], r["complete"])) for r in row))


# ------------------------------------------------------------------ tables
completion(Q3, "Sixteen draws of each question on the distributed baselines (pass 3)")
tags = [t for t in Q3 if t.endswith("_k562") and read.complete(Q3[t])]
within, between = [], []
for i, a in enumerate(tags):
    A = [d["top_up"][:25] for d in read.complete(Q3[a])]
    within += [jacc(A[m], A[n]) for m in range(len(A)) for n in range(m + 1, len(A))]
    for b in tags[i + 1:]:
        between += [jacc(x, y) for x in A for y in (d["top_up"][:25] for d in read.complete(Q3[b]))]
print("\nOverlap of the 25 strongest up genes: within a question %.3f (%d pairs), between questions %.3f (%d pairs)"
      % (np.mean(within), len(within), np.mean(between), len(between)))

KD = [("a_myc_k562", "MYC"), ("b_bcl11a_k562", "BCL11A"), ("b2_zbtb7a_k562", "ZBTB7A"), ("b3_gata1_k562", "GATA1"),
      ("b4_klf1_k562", "KLF1"), ("c_cd47_k562", "CD47"), ("d_sirpa_k562", "SIRPA"), ("e_gba1_k562", "GBA1")]
print("\nThe knocked-down gene in the answers to its own knockdown (pass 3)")
for t, g in KD:
    if g == "GBA1":  # the K562 gene list has no symbol GBA1, so the answers cannot name it
        continue
    r = read.read_gene(Q3[t], g)
    print("  %-8s listed down in %2d and up in %2d of %2d complete draws (both ways in %d)"
          % (g, r["down"], r["up"], r["complete"], r["both"]))

ERY3 = ["b_bcl11a_k562", "b2_zbtb7a_k562", "b4_klf1_k562", "b3_gata1_k562"]
ERY5 = ["p_bcl11a_k562pb", "p_zbtb7a_k562pb", "p_klf1_k562pb", "p_gata1_k562pb"]
genes_table(Q3, ERY3, ["HBG1", "HBG2"], "Fetal globin, single control cell (pass 3)")
completion(Q5, "The same knockdowns on the pooled K562 baseline (pass 5)")
genes_table(Q5, ERY5, ["HBG1", "HBG2"], "Fetal globin, pooled baseline (pass 5)")
genes_table(Q3, ["c_cd47_k562", "d_sirpa_k562"], ["CD47", "SIRPA"], "The clearance axis (pass 3)")

mono = json.load(open(os.path.join(HERE, "data", "monocyte_baseline.json")))
counts = np.asarray(mono["profiles"]["pooled"]["counts"])
order = np.argsort(counts)[::-1]
rank = {mono["genes"][j]: i + 1 for i, j in enumerate(order)}
RECEPTOR = ["CD14", "CD36", "STAT1", "HMOX1", "CD163", "CD47", "SIRPA", "MERTK"]
print("\nThe pooled monocyte baseline: %d cells, %d of %d genes with counts; the prompt shows ranks 1-1000"
      % (mono["profiles"]["pooled"]["n_cells"], int((counts > 0).sum()), len(counts)))
print("  " + ", ".join("%s %d" % (g, rank[g]) for g in RECEPTOR))

completion(Q4, "Cytokines on the monocyte baseline (pass 4)")
gt = json.load(open(os.path.join(HERE, "benchmark", "ground_truth.json")))["pairs"]
panel = []
print("\nThe pairs with a direction from a primary source (pooled baseline)")
for row in gt:
    t = row["tags"][0]
    if t not in Q4:
        continue
    for g in row["genes"]:
        r = read.read_gene(Q4[t], g)
        c = read.score(r["up"], r["down"], row["expected"])
        panel.append(c)
        print("  %-18s %-7s expected %-5s complete %2d  up %2d  down %2d  %s"
              % (row["question"], g, row["expected"], r["complete"], r["up"], r["down"], c))
print("  agrees in %d of %d pairs" % (panel.count("agrees"), len(panel)))

IF5 = ["m_ifng_pooled_T12142"] + ["m_ifng_donor_Normal%d_T12142" % i for i in (1, 2, 3, 4)]
five = {}
print("\nInterferon gamma over its five baselines (pooled and four donors)")
for row in gt:
    if row["tags"][0] != "m_ifng_pooled_T12142":
        continue
    g = row["genes"][0]
    r = read.read_gene([Q4[t] for t in IF5], g)
    five[g] = (r, read.score(r["up"], r["down"], row["expected"]))
    print("  %-7s expected %-5s complete %2d of %d  up %2d  down %2d  %s"
          % (g, row["expected"], r["complete"], r["draws"], r["up"], r["down"], five[g][1]))

# The simplest alternative: the data-set average, which the model returns for every gene its answer
# does not list (Eq. 1; the CellGemma report's mean-shift baseline). Scored through the table route,
# export and then score-csv, which is what anyone scoring another model uses.
truth = json.load(open(os.path.join(HERE, "benchmark", "ground_truth.json")))
print("\nThe data-set average against the same directions")
ex4 = table.export(Q4, truth)
rows4, tot4 = table.score({(r["question"], r["gene"]): (r["up"], r["down"], r["n"]) for r in ex4}, truth,
                          {(r["question"], r["gene"]): r["dataset_average"] for r in ex4})
print(table.format_score(rows4, tot4, "the model, pooled monocytes (pass 4),"))
ex5 = table.export(Q5, truth)
rows5, tot5 = table.score({(r["question"], r["gene"]): (r["up"], r["down"], r["n"]) for r in ex5}, truth,
                          {(r["question"], r["gene"]): r["dataset_average"] for r in ex5})
print(table.format_score(rows5, tot5, "the model, pooled K562 (pass 5),"))
exp5 = {row["genes"][0]: row["expected"] for row in gt if row["tags"][0] == IF5[0]}
avg5 = {g: Q4[IF5[0]]["summary_over_finished_draws"]["watch"][g]["fallback"] for g in exp5}
assert all(Q4[t]["summary_over_finished_draws"]["watch"][g]["fallback"] == avg5[g] for t in IF5 for g in exp5)
move5 = [g for g in exp5 if exp5[g] != "none"]
model5 = sum(five[g][1] == "agrees" for g in move5)
average5 = sum((avg5[g] > 0) == (exp5[g] == "up") for g in move5)
print("  interferon gamma over five baselines: of the %d pairs that should move the model has %d and the average %d"
      % (len(move5), model5, average5))

# Pass 7: the five cytokines of the panel asked again on PBS-treated CD14 monocytes of the Parse
# cytokine experiment, the control cells of that experiment (Section 4.5). The profile is not in this
# repository (its source is CC BY-NC); the answers are. The same literature directions, with the
# tags p_ in place of m_.
completion(Q7, "The five panel cytokines on PBS-treated CD14 monocytes of the Parse experiment (pass 7)")
FIVE = ("ifng", "il6", "tnf", "il10", "il4")
truth7 = {"pairs": [dict(row, tags=["p" + row["tags"][0][1:]]) for row in gt
                    if row["tags"][0] in ["m_%s_pooled_T12142" % q for q in FIVE]]}
ex7 = table.export(Q7, truth7)
rows7, tot7 = table.score({(r["question"], r["gene"]): (r["up"], r["down"], r["n"]) for r in ex7}, truth7,
                          {(r["question"], r["gene"]): r["dataset_average"] for r in ex7})
print(table.format_score(rows7, tot7, "the model, Parse PBS CD14 monocytes (pass 7),"))

# the two tables in benchmark/ must be what export writes from these results
fresh = table.export({**Q4, **Q5}, truth)
with open(os.path.join(HERE, "benchmark", "cellgemma_answers.csv"), newline="") as fh:
    committed = [(r["question"], r["gene"], int(r["up"]), int(r["down"]), int(r["n"]), round(float(r["dataset_average"]), 6))
                 for r in csv.DictReader(fh)]
if committed != [(r["question"], r["gene"], r["up"], r["down"], r["n"], round(r["dataset_average"], 6)) for r in fresh] \
        or table.load_reference(os.path.join(HERE, "benchmark", "dataset_average.csv")) != {
            (r["question"], r["gene"]): round(r["dataset_average"], 6) for r in fresh}:
    raise SystemExit("benchmark/cellgemma_answers.csv or benchmark/dataset_average.csv is not what "
                     "python -m cgread export results/pass4 results/pass5 writes")

T6 = ["t_ifng_mono_temp0p7", "t_ifng_mono_temp0p5", "t_ifng_mono_temp0p3", "t_ifng_mono_temp0p1"]
completion(Q6, "The interferon gamma question at four sampling temperatures, and a K562 control (pass 6)")

LOAD = json.load(open(R("gpu", "model_load_seconds.json"))) if os.path.exists(R("gpu", "model_load_seconds.json")) else {}
print("\nWhat one usable answer costs (the MYC question, sixteen draws)")
gpu = {}
for tag, q in QG.items():
    if "draws" not in q:
        continue
    card = tag.split("_")[-1]
    gpu[card] = (q["seconds"] / q["n_draws"], q["seconds"] / q["n_finished"], q["n_finished"])
    print("  %-10s model load %6s s   per draw %5.1f s   complete %2d/%d   per usable answer %5.1f s"
          % (card, LOAD.get(card, "--"), gpu[card][0], q["n_finished"], q["n_draws"], gpu[card][1]))

# ------------------------------------------------------------------ checks
myc = Q3["a_myc_k562"]
cd47 = read.read_gene(Q3["c_cd47_k562"], "CD47")
checks = [
    ("MYC question: complete draws", 14, myc["n_finished"]),
    ("MYC question: overlap of the top-25 up lists", 0.32, round(float(np.mean(myc["summary_over_finished_draws"]["jaccard_top25_up_between_draws"])), 2)),
    ("MYC question: tokens of the prompt", 4484, myc["prompt_tokens"]),
    ("MYC question: PSAP listed up", 14, read.read_gene(myc, "PSAP")["up"]),
    ("MYC question: MYC listed down", 13, read.read_gene(myc, "MYC")["down"]),
    ("CD47 knockdown: CD47 listed up", 6, cd47["up"]),
    ("CD47 knockdown: CD47 listed down", 9, cd47["down"]),
    ("CD47 knockdown: both ways", 2, cd47["both"]),
    ("overlap within a question", 0.233, round(float(np.mean(within)), 3)),
    ("overlap between questions", 0.120, round(float(np.mean(between)), 3)),
    ("pairs within / between", (463, 2858), (len(within), len(between))),
    ("pass 3: complete draws of the eight knockdowns", 82, sum(Q3[t]["n_finished"] for t, _ in KD)),
    ("pass 3: complete draws of the drug question", 0, Q3["f_panobinostat_tahoe"]["n_finished"]),
    ("pass 5: complete draws", 59, sum(q["n_finished"] for q in Q5.values())),
    ("monocyte baseline: genes with counts", 14624, int((counts > 0).sum())),
    ("ranks of CD14, CD36, STAT1, HMOX1, CD163, CD47, SIRPA, MERTK",
     (162, 411, 482, 884, 1499, 1505, 1570, 8250), tuple(rank[g] for g in RECEPTOR)),
    ("pass 4: complete draws of 192", 42, sum(q["n_finished"] for q in Q4.values())),
    ("verified pairs that agree, of twelve", 6, panel.count("agrees")),
    ("interferon gamma, five baselines: complete draws", 20, five["STAT1"][0]["complete"]),
    ("interferon gamma, five baselines: directions that hold, of six", 5, sum(c == "agrees" for _, c in five.values())),
    ("interferon gamma, five baselines: CD163 and MERTK listed down", (20, 20), (five["CD163"][0]["down"], five["MERTK"][0]["down"])),
    ("data-set average: pooled panel, pairs that agree, of those with a direction", (6, 11),
     (tot4["ref_agrees"], tot4["ref_scored"])),
    ("the table route gives the same panel: model agrees, of twelve", (6, 12), (tot4["agrees"], tot4["pairs"])),
    ("interferon gamma, five baselines: the five pairs that should move, model and average", (5, 3), (model5, average5)),
    ("fetal globin, pooled K562: pairs that agree of eight, model and average", (5, 2, 8),
     (tot5["agrees"], tot5["ref_agrees"], tot5["pairs"])),
    ("four temperatures: complete draws of 64", 14, sum(Q6[t]["n_finished"] for t in T6)),
    ("seconds per usable answer, H100 and L40S", (75.7, 75.2), (round(gpu["h100"][1], 1), round(gpu["l40s"][1], 1))),
    ("seconds per usable answer, RTX PRO 6000 Blackwell and RTX 3090", (38.5, 180.9),
     (round(gpu["blackwell"][1], 1), round(gpu["3090"][1], 1))),
    ("pass 7: complete draws of 80 on the Parse PBS CD14 profile", 28, sum(q["n_finished"] for q in Q7.values())),
    ("the same five questions on the atlas profile: complete draws of 80", 10,
     sum(Q4["m_%s_pooled_T12142" % q]["n_finished"] for q in FIVE)),
    ("pass 7: complete draws of IL-10, IL-6, TNF, IL-4 and IFN-gamma", (15, 11, 1, 1, 0),
     tuple(Q7["p_%s_pooled_T12142" % q]["n_finished"] for q in ("il10", "il6", "tnf", "il4", "ifng"))),
    ("pass 7: pairs with an answer, model agrees, average agrees", (6, 3, 3),
     (tot7["pairs"], tot7["agrees"], tot7["ref_agrees"])),
]
print("\nHeadline numbers of the paper against these results")
bad = 0
for name, paper, here in checks:
    ok = paper == here
    bad += not ok
    print("  %-4s %-62s paper %-48s here %s" % ("ok" if ok else "DIFF", name, paper, here))
print("\n%d of %d headline numbers reproduced" % (len(checks) - bad, len(checks)))
raise SystemExit(1 if bad else 0)
