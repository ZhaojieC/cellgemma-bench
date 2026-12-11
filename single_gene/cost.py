"""What a question costs: the timing of every run of the single-gene study, from the stored answers.

No GPU and no model: numpy only.

    python single_gene/cost.py            # prints the cost tables
    python single_gene/cost.py --check    # compares every number with the paper

The model writes an answer one token at a time, so the price of a question is the number of
tokens it decodes. One generate call returns a batch of sequences and runs until every sequence
in the batch has stopped, so a batch costs its longest draw:

    steps = sum over batches of max(new_tokens + 1 if the draw ended itself) over the batch

The +1 is the end token, which a draw that ran to the token budget never gets. "seconds" in each
record is generate time alone; loading the model is not in it (results/gpu/model_load_seconds.json
holds that separately). Draws were decoded eight at a time, and two at a time on the 3090, which
is the only card that cannot hold eight streams of this context; pass --batch to change it.

Reading rules, the same as everywhere else here: only draws the model ended itself are usable, and
listed up and listed down are never added.

The questions are results/pass5, pass9, pass10 and pass11 on one H100. The four cards of
results/gpu are one common question from the first study, repriced per decode step.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PASSES = ("pass5", "pass9", "pass10", "pass11")
BASE = "K562 pseudobulk"
CARDS = (("blackwell", "RTX PRO 6000 Blackwell", 8), ("h100", "H100 80GB HBM3", 8),
         ("l40s", "L40S", 8), ("3090", "GeForce RTX 3090", 2))

# every cost number of the paper, for --check: label, value, absolute tolerance
PAPER = """questions 83 0
draws 1344 0
gpu_hours 23.3 0.05
slope_ms_per_step 44.95 0.01
r2 0.997 0.001
rate_median_ms 44.6 0.05
rate_cv_percent 1.2 0.05
steps_min_thousand 2.4 0.05
steps_max_thousand 46.5 0.05
batches 168 0
batches_to_budget 154 0
batches_early 14 0
batches_early_median 2961 1
steps_million 1.88 0.005
steps_million_if_all_at_budget 1.98 0.005
seconds_per_question_mean 1012 1
tokens_million 9.89 0.005
tokens_million_complete 2.27 0.005
k562_draws 896 0
k562_usable 513 0
k562_seconds_per_usable 106.6 0.05
k562_shown_seconds_per_usable 105.1 0.05
k562_not_shown_seconds_per_usable 107.5 0.05
liver_draws 112 0
liver_usable 18 0
liver_at_budget_percent 84 0.5
liver_seconds_per_usable 410.5 0.05
liver_factor 3.9 0.05
complete_over_4000_percent 28 0.5
ms_per_step_blackwell 40.0 0.05
ms_per_step_h100 44.5 0.05
ms_per_step_l40s 64.7 0.05
ms_per_step_3090 73.2 0.05
l40s_slower_percent 45 0.5
steps_l40s 17423 0
steps_h100 23800 0"""


def steps_of(draws, batch):
    """Decode steps of a list of draws, decoded `batch` at a time in the order they were run."""
    return sum(max(d["new_tokens"] + (1 if d["finished"] else 0) for d in draws[i:i + batch])
               for i in range(0, len(draws), batch))


def read_questions():
    out = []
    for p in PASSES:
        for f in sorted(glob.glob(os.path.join(ROOT, "results", p, "*.json"))):
            r = json.load(open(f))
            if r.get("draws"):
                out.append(r)
    return out


def read_scored():
    """tag -> (baseline, shown) for the scored knockdowns; the name-test records are not in it."""
    path = os.path.join(HERE, "out", "knockdown_scores.csv")
    return {r["tag"]: (r["baseline"], r["shown"] == "True") for r in csv.DictReader(open(path))}


def cost(batch):
    recs = read_questions()
    scored = read_scored()
    c = dict(questions=len(recs), draws=0, complete=0, batches=0, batches_to_budget=0,
             steps=0, steps_if_all_at_budget=0, seconds=0.0, tokens=0, tokens_complete=0)
    early, rate, q_steps, q_sec, complete_len = [], [], [], [], []
    grp = {}
    for r in recs:
        dr = r["draws"]
        st = steps_of(dr, batch)
        for i in range(0, len(dr), batch):
            b = dr[i:i + batch]
            c["batches"] += 1
            c["steps_if_all_at_budget"] += r["token_budget"]
            if any(not d["finished"] for d in b):
                c["batches_to_budget"] += 1
            else:
                early.append(max(d["new_tokens"] for d in b))
        c["draws"] += len(dr)
        c["complete"] += sum(1 for d in dr if d["finished"])
        c["seconds"] += r["seconds"]
        c["steps"] += st
        c["tokens"] += sum(d["new_tokens"] for d in dr)
        c["tokens_complete"] += sum(d["new_tokens"] for d in dr if d["finished"])
        complete_len += [d["new_tokens"] for d in dr if d["finished"]]
        rate.append(1000.0 * r["seconds"] / st)
        q_steps.append(st)
        q_sec.append(r["seconds"])
        keys = []
        if r["tag"] in scored:                                 # a scored knockdown question
            b0, shown = scored[r["tag"]]
            keys.append(b0)
            if b0 == BASE:
                keys.append("%s, %s" % (BASE, "shown" if shown else "not shown"))
        for k in keys:
            g = grp.setdefault(k, dict(seconds=0.0, draws=0, usable=0, at_budget=0))
            g["seconds"] += r["seconds"]
            g["draws"] += len(dr)
            g["usable"] += sum(1 for d in dr if d["finished"])
            g["at_budget"] += sum(1 for d in dr if not d["finished"])
    a = np.polyfit(q_steps, q_sec, 1)
    resid = np.array(q_sec) - np.polyval(a, q_steps)
    c["slope_ms"] = 1000.0 * a[0]
    c["r2"] = 1.0 - np.sum(resid ** 2) / np.sum((np.array(q_sec) - np.mean(q_sec)) ** 2)
    c["rate_median"] = float(np.median(rate))
    c["rate_cv"] = float(np.std(rate, ddof=1) / np.mean(rate))
    c["steps_min"], c["steps_max"] = min(q_steps), max(q_steps)
    c["early"] = early
    c["seconds_mean"] = c["seconds"] / len(recs)
    c["complete_len"] = complete_len
    c["groups"] = grp
    cards = []
    for tag, name, bs in CARDS:
        r = json.load(open(os.path.join(ROOT, "results", "gpu", "g_myc_k562_%s.json" % tag)))
        st = steps_of(r["draws"], bs)
        cards.append(dict(tag=tag, name=name, batch=bs, steps=st, seconds=r["seconds"],
                          ms=1000.0 * r["seconds"] / st,
                          usable=sum(1 for d in r["draws"] if d["finished"])))
    c["cards"] = cards
    return c


def table(c):
    g = c["groups"]
    k, s, n = g[BASE], g["%s, shown" % BASE], g["%s, not shown" % BASE]
    liver = g["liver macrophage"]
    long4000 = sum(1 for x in c["complete_len"] if x > 4000)
    print("the set")
    print("  questions %d   draws %d   usable %d   GPU-hours %.1f"
          % (c["questions"], c["draws"], c["complete"], c["seconds"] / 3600.0))
    print("  decode steps %d, or %d with every batch at the token budget"
          % (c["steps"], c["steps_if_all_at_budget"]))
    print("  batches %d, of which %d hold a draw that ran to the budget; the other %d stopped at "
          "a median of %d tokens"
          % (c["batches"], c["batches_to_budget"], len(c["early"]), np.median(c["early"])))
    print("  tokens %d generated, %d of them in draws that ended and can be read"
          % (c["tokens"], c["tokens_complete"]))
    print("  seconds per question: measured mean %.1f, every batch at the budget %.0f"
          % (c["seconds_mean"],
             c["steps_if_all_at_budget"] / c["questions"] * c["slope_ms"] / 1000.0))
    print("the rate")
    print("  fit over the questions: %.2f ms per step, R2 = %.4f" % (c["slope_ms"], c["r2"]))
    print("  per question: median %.1f ms, coefficient of variation %.1f per cent"
          % (c["rate_median"], 100.0 * c["rate_cv"]))
    print("  steps per question: %d to %d" % (c["steps_min"], c["steps_max"]))
    print("per usable answer")
    for lab, x in (("K562 pseudobulk", k), ("  shown", s), ("  not shown", n),
                   ("liver macrophage", liver)):
        print("  %-18s draws %4d   usable %3d   at the budget %3.0f%%   %7.1f s per usable answer"
              % (lab, x["draws"], x["usable"], 100.0 * x["at_budget"] / x["draws"],
                 x["seconds"] / x["usable"]))
    print("  liver macrophage over K562 pseudobulk: factor %.2f"
          % ((liver["seconds"] / liver["usable"]) / (k["seconds"] / k["usable"])))
    print("  complete draws longer than 4000 tokens: %d of %d (%.0f per cent)"
          % (long4000, len(c["complete_len"]), 100.0 * long4000 / len(c["complete_len"])))
    print("the cards, one common question of the first study")
    for d in c["cards"]:
        print("  %-26s %2d draws at a time   steps %6d   %6.1f s   %.1f ms per step   usable %d"
              % (d["name"], d["batch"], d["steps"], d["seconds"], d["ms"], d["usable"]))


def values(c):
    g = c["groups"]
    k, s, n = g[BASE], g["%s, shown" % BASE], g["%s, not shown" % BASE]
    liver = g["liver macrophage"]
    card = {d["tag"]: d for d in c["cards"]}
    long4000 = sum(1 for x in c["complete_len"] if x > 4000)
    v = dict(questions=c["questions"], draws=c["draws"], gpu_hours=c["seconds"] / 3600.0,
             slope_ms_per_step=c["slope_ms"], r2=c["r2"], rate_median_ms=c["rate_median"],
             rate_cv_percent=100.0 * c["rate_cv"],
             steps_min_thousand=c["steps_min"] / 1000.0, steps_max_thousand=c["steps_max"] / 1000.0,
             batches=c["batches"], batches_to_budget=c["batches_to_budget"],
             batches_early=len(c["early"]), batches_early_median=float(np.median(c["early"])),
             steps_million=c["steps"] / 1e6,
             steps_million_if_all_at_budget=c["steps_if_all_at_budget"] / 1e6,
             seconds_per_question_mean=c["seconds_mean"], tokens_million=c["tokens"] / 1e6,
             tokens_million_complete=c["tokens_complete"] / 1e6,
             k562_draws=k["draws"], k562_usable=k["usable"],
             k562_seconds_per_usable=k["seconds"] / k["usable"],
             k562_shown_seconds_per_usable=s["seconds"] / s["usable"],
             k562_not_shown_seconds_per_usable=n["seconds"] / n["usable"],
             liver_draws=liver["draws"], liver_usable=liver["usable"],
             liver_at_budget_percent=100.0 * liver["at_budget"] / liver["draws"],
             liver_seconds_per_usable=liver["seconds"] / liver["usable"],
             liver_factor=(liver["seconds"] / liver["usable"]) / (k["seconds"] / k["usable"]),
             complete_over_4000_percent=100.0 * long4000 / len(c["complete_len"]),
             l40s_slower_percent=100.0 * (card["l40s"]["ms"] / card["h100"]["ms"] - 1.0),
             steps_l40s=card["l40s"]["steps"], steps_h100=card["h100"]["steps"])
    for d in c["cards"]:
        v["ms_per_step_%s" % d["tag"]] = d["ms"]
    return v


def check(c):
    v = values(c)
    ok = 0
    rows = [ln.split() for ln in PAPER.strip().splitlines()]
    for name, want, tol in rows:
        want, tol = float(want), float(tol)
        got = v[name]
        good = abs(got - want) <= tol + 1e-9 if tol else abs(round(got) - want) < 1e-9
        ok += good
        print("%-34s paper %10.4g   here %10.4g   %s"
              % (name, want, got, "ok" if good else "FAIL"))
    print("%d of %d numbers reproduced" % (ok, len(rows)))
    return ok == len(rows)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8, help="draws decoded at a time (default 8)")
    ap.add_argument("--check", action="store_true", help="compare every number with the paper")
    a = ap.parse_args(argv)
    c = cost(a.batch)
    if a.check:
        return 0 if check(c) else 1
    table(c)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
