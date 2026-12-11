"""Score the gene knockdowns of the single-gene disease study from the stored answers.

No GPU and no model: numpy and scipy only.

    python single_gene/score_knockdowns.py            # prints the tables, writes single_gene/out/
    python single_gene/score_knockdowns.py --check    # recomputes and compares with single_gene/out/

Reading rules, the same as in the first paper:
- only draws the model ended itself count ("complete");
- listed up and listed down are counted separately and never added.

Per knockdown: the rank of the knocked-down gene in the baseline, whether the prompt shows it
(first 1000 genes of the Source line), the complete draws, and in how many of them the gene is
listed down or up in its own knockdown.
Groups: shown and not shown, on the K562 pseudobulk (results/pass5, pass9, pass10, pass11) and,
as a second set, on the single K562 cell of the model card (results/pass3). The 21 name-test
records of pass11 are left out here (their prompt carries an edit); score_nametest.py reads those.
Overlap: Jaccard index of the first 100 genes listed down (and up) between two complete draws of
the same knockdown and of two different knockdowns on the K562 pseudobulk.
Gaucher: for every result of pass 10, what the complete draws list for the genes of
ground_truth_gaucher.json (GBA1 against the other knockdowns as controls).

The ranks come from baseline_ranks.csv. It holds, for the three baselines, every knocked-down
gene and every gene of ground_truth_gaucher.json. To build it again from the files distributed
with the model (needs huggingface_hub and access to google/cellgemma-e4b):

    python single_gene/score_knockdowns.py --rebuild-baselines
"""
import argparse
import csv
import glob
import itertools
import json
import os
import sys
import tempfile

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RANKS = os.path.join(HERE, "baseline_ranks.csv")
TRUTH = os.path.join(HERE, "ground_truth_gaucher.json")
MAC = os.path.join(ROOT, "data", "macrophage_baselines.json")
CUT = 1000
PASSES = (("pass3", lambda t: "K562 cell 0"),
          ("pass5", lambda t: "K562 pseudobulk"),
          ("pass9", lambda t: "K562 pseudobulk" if t.endswith("_k562pb") else "liver macrophage"),
          ("pass10", lambda t: "K562 pseudobulk" if "_k562pb" in t else "macrophage"),
          ("pass11", lambda t: "K562 pseudobulk" if "_k562pb" in t else "macrophage"))
TABLES = ("knockdown_scores.csv", "knockdown_summary.json", "knockdown_overlap.csv",
          "knockdown_common_genes.csv", "gaucher_truth_counts.csv")


# ------------------------------------------------------------------ baselines
def one_baseline(genes, v, mean_line):
    # cgread.model.top_genes orders with np.argsort(v)[::-1]. Many genes share a value (6,219
    # genes of the single cell take 136 values) and np.argsort is not stable, so the order inside
    # a block of equal values depends on the run. A stable sort of -v keeps the gene list's order
    # there, which is what the model's own prompt shows.
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(-v, kind="stable")
    rank = {genes[i]: r + 1 for r, i in enumerate(order)}
    pos = [i for i in order if v[i] > 0]
    source = [genes[i] for i in pos[:CUT]]
    mean_line = np.asarray(mean_line, dtype=np.float64)
    mline = [genes[i] for i in np.argsort(-mean_line, kind="stable") if mean_line[i] > 0][:CUT]
    # the value of the last gene the prompt shows. A gene that equals it sits on the cut, so the tie
    # rule decides whether the prompt shows it.
    cut = float(v[pos[CUT - 1]]) if len(pos) >= CUT else 0.0
    return {"rank": rank, "value": dict(zip(genes, map(float, v))), "source": set(source),
            "mean_line": set(mline), "cut": cut,
            "no_counts": {g for g, x in zip(genes, v) if x <= 0}}


def baselines_from_model():
    """The three baselines, from the files distributed with the model and the macrophage profile."""
    sys.path.insert(0, ROOT)
    from cgread import model

    controls = model.hub_json("controls_sample.json")["k562"]
    md = model.hub_json("decoders/k562/mean_delta_global.json")
    out = {}
    for name, bl in (("K562 pseudobulk", model.distributed_pool(controls, md)),
                     ("K562 cell 0", model.distributed_cell(controls, md, 0))):
        out[name] = one_baseline(bl.genes, bl.expr, np.maximum(0.0, bl.expr + bl.mean))
    # liver macrophage pseudobulk in the order of the prompt; no mean line is read for it
    mac = json.load(open(MAC))
    mg = [g.upper() for g in mac["genes"]]
    mv = np.array(mac["profiles"]["liver macrophage"]["counts"], dtype=np.float64)
    lm = one_baseline(mg, mv, np.zeros_like(mv))
    lm["mean_line"] = set()
    out["liver macrophage"] = lm
    return out


def rebuild_baselines(kds):
    truth = json.load(open(TRUTH))
    need = sorted({k["gene"] for k in kds} | {g for p in truth["pairs"] for g in p["genes"]})
    base = baselines_from_model()
    with open(RANKS, "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(["baseline", "gene", "on_gene_list", "rank", "shown", "in_mean_line", "no_counts",
                    "tie_at_cut"])
        for name in ("K562 pseudobulk", "K562 cell 0", "liver macrophage"):
            b = base[name]
            for g in need:
                on = g in b["rank"]
                w.writerow([name, g, on, b["rank"][g] if on else "", g in b["source"],
                            g in b["mean_line"], on and g in b["no_counts"],
                            on and b["value"][g] == b["cut"]])
    print("wrote", RANKS, "(%d genes, 3 baselines)" % len(need))


def baselines():
    out = {}
    for r in csv.DictReader(open(RANKS)):
        b = out.setdefault(r["baseline"], {"rank": {}, "source": set(), "mean_line": set(),
                                           "no_counts": set(), "tie_at_cut": set(), "known": set()})
        g = r["gene"]
        b["known"].add(g)
        if r["on_gene_list"] == "True":
            b["rank"][g] = int(r["rank"])
        for col, key in (("shown", "source"), ("in_mean_line", "mean_line"), ("no_counts", "no_counts"),
                         ("tie_at_cut", "tie_at_cut")):
            if r[col] == "True":
                b[key].add(g)
    return out


def known(b, gene, where):
    if gene not in b["known"]:
        raise SystemExit("%s: %s is not in baseline_ranks.csv; run with --rebuild-baselines" % (where, gene))


# ------------------------------------------------------------------ answers
def named(draw, gene):
    if gene in draw.get("watch", {}):
        return draw["watch"][gene]["named"]
    return None


def load_knockdowns():
    rows = []
    for folder, base_of in PASSES:
        for f in sorted(glob.glob(os.path.join(ROOT, "results", folder, "*.json"))):
            r = json.load(open(f))
            if not str(r.get("perturbation", "")).startswith("Gene knockdown: "):
                continue
            # a prompt the name test edited is not a plain knockdown question; score_nametest.py
            # reads those records
            if (r.get("prompt_edit") or {}).get("mode"):
                continue
            gene = r["perturbation"].split("\n")[0][len("Gene knockdown: "):].split()[0].upper()
            rows.append({"folder": folder, "tag": r["tag"], "baseline": base_of(r["tag"]), "gene": gene, "result": r})
    return rows


def score(kds, OUT):
    base = baselines()
    table = []
    for k in kds:
        r = k["result"]
        ok = [d for d in r["draws"] if d["finished"]]
        b = base.get(k["baseline"])
        row = {"folder": k["folder"], "tag": k["tag"], "baseline": k["baseline"], "gene": k["gene"],
               "draws": r["n_draws"], "complete": len(ok)}
        if b:
            g = k["gene"]
            known(b, g, k["tag"])
            row["rank"] = b["rank"].get(g, "")
            row["on_gene_list"] = g in b["rank"]
            row["shown"] = g in b["source"]
            row["in_mean_line"] = g in b["mean_line"]
            # no counts in the baseline: the rank among such genes is arbitrary and is not reported
            row["no_counts"] = g in b["no_counts"]
            # reported so that a gene sitting on the cut is never silent
            row["tie_at_cut"] = g in b["tie_at_cut"]
        else:
            row.update(rank="", on_gene_list="", shown="", in_mean_line="", no_counts="", tie_at_cut="")
        nm = [named(d, k["gene"]) for d in ok]
        stored = [x for x in nm if x is not None]
        can_name = bool(b) and row["on_gene_list"]
        row["target_down"] = sum("down" in x for x in stored) if can_name else (0 if b else "")
        row["target_up"] = sum("up" in x for x in stored) if can_name else (0 if b else "")
        row["target_both"] = sum(x == "updown" for x in stored) if can_name else (0 if b else "")
        row["target_stored"] = len(stored)
        if can_name and len(stored) != len(ok):
            raise SystemExit("%s: target %s not stored in every complete draw" % (k["tag"], k["gene"]))
        row["mean_genes_down"] = round(float(np.mean([d["n_down"] for d in ok])), 1) if ok else ""
        row["mean_genes_up"] = round(float(np.mean([d["n_up"] for d in ok])), 1) if ok else ""
        table.append(row)

    cols = ["folder", "tag", "baseline", "gene", "rank", "on_gene_list", "shown", "in_mean_line", "draws",
            "complete", "target_down", "target_up", "target_both", "mean_genes_down", "mean_genes_up", "no_counts",
            "tie_at_cut"]
    with open(os.path.join(OUT, "knockdown_scores.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print("%-6s %-22s %-17s %-8s %6s %-5s %-5s %8s %5s %5s" % (
        "pass", "tag", "baseline", "gene", "rank", "shown", "mean", "complete", "down", "up"))
    for t in sorted(table, key=lambda t: (t["baseline"], not t["shown"] if t["shown"] != "" else 2,
                                           t["rank"] if isinstance(t["rank"], int) else 10 ** 6)):
        print("%-6s %-22s %-17s %-8s %6s %-5s %-5s %5d/%-2d %5s %5s" % (
            t["folder"], t["tag"], t["baseline"], t["gene"], t["rank"] if t["rank"] != "" else "-",
            t["shown"], t["in_mean_line"], t["complete"], t["draws"], t["target_down"], t["target_up"]))

    tie = [t for t in table if t["tie_at_cut"] is True]
    if tie:
        print("\non the cut (the tie rule decides whether the prompt shows it): %s" % ", ".join(
            "%s %s rank %s shown %s" % (t["gene"], t["baseline"], t["rank"], t["shown"]) for t in tie))

    summary = {"cut": CUT, "groups": {}}
    for bname in ("K562 pseudobulk", "K562 cell 0"):
        for shown in (True, False):
            # a gene that is not on the gene list cannot be listed by any answer: left out of the target test
            sel = [t for t in table if t["baseline"] == bname and t["shown"] is shown and t["on_gene_list"]]
            comp, draws = sum(t["complete"] for t in sel), sum(t["draws"] for t in sel)
            down, up = sum(t["target_down"] for t in sel), sum(t["target_up"] for t in sel)
            fr = [t["target_down"] / t["complete"] for t in sel if t["complete"]]
            key = "%s|%s" % (bname, "shown" if shown else "not shown")
            summary["groups"][key] = {
                "questions": len(sel), "genes": sorted({t["gene"] for t in sel}), "draws": draws, "complete": comp,
                "target_down": down, "target_up": up,
                "questions_with_complete_draw": len(fr),
                "questions_target_down_in_most": sum(f > 0.5 for f in fr),
                "questions_target_never_down": sum(f == 0 for f in fr),
                "per_question_fraction_down": [round(f, 3) for f in fr]}
            print("\n%s, %s: %d questions, %d of %d draws complete, target listed down in %d and up in %d of the "
                  "complete draws; down in most draws for %d of %d questions, never for %d" % (
                      bname, "shown" if shown else "not shown", len(sel), comp, draws, down, up,
                      sum(f > 0.5 for f in fr), len(fr), sum(f == 0 for f in fr)))
        a = summary["groups"][bname + "|shown"]
        n = summary["groups"][bname + "|not shown"]
        if a["per_question_fraction_down"] and n["per_question_fraction_down"]:
            both = a["per_question_fraction_down"] + n["per_question_fraction_down"]
            mw = stats.mannwhitneyu(a["per_question_fraction_down"], n["per_question_fraction_down"],
                                    alternative="two-sided",
                                    method="exact" if len(set(both)) == len(both) else "asymptotic")
            fe = stats.fisher_exact([[a["target_down"], a["complete"] - a["target_down"]],
                                     [n["target_down"], n["complete"] - n["target_down"]]])
            fc = stats.fisher_exact([[a["complete"], a["draws"] - a["complete"]],
                                     [n["complete"], n["draws"] - n["complete"]]])
            summary["groups"][bname + "|test"] = {
                "mann_whitney_per_question_fraction_down_p": float(mw.pvalue),
                "fisher_pooled_draws_down_p": float(fe.pvalue), "fisher_complete_draws_p": float(fc.pvalue)}
            print("  per-question fraction down, Mann-Whitney p = %.3g; pooled draws, Fisher p = %.3g; "
                  "complete draws shown against not shown, Fisher p = %.3g" % (mw.pvalue, fe.pvalue, fc.pvalue))
    summary["not_on_gene_list"] = {bname: sorted({t["gene"] for t in table if t["baseline"] == bname and not t["on_gene_list"]})
                                   for bname in ("K562 pseudobulk", "K562 cell 0")}
    mac = [t for t in table if t["baseline"] == "liver macrophage"]
    summary["liver_macrophage"] = {"questions": len(mac), "draws": sum(t["draws"] for t in mac),
                                   "complete": sum(t["complete"] for t in mac),
                                   "per_question": {t["gene"]: t["complete"] for t in mac},
                                   "questions_with_complete_draw": sum(t["complete"] > 0 for t in mac),
                                   "shown": sorted(t["gene"] for t in mac if t["shown"] is True),
                                   "not_shown": sorted(t["gene"] for t in mac if t["shown"] is False),
                                   "complete_shown": sum(t["complete"] for t in mac if t["shown"] is True),
                                   "draws_shown": sum(t["draws"] for t in mac if t["shown"] is True),
                                   "complete_not_shown": sum(t["complete"] for t in mac if t["shown"] is False),
                                   "draws_not_shown": sum(t["draws"] for t in mac if t["shown"] is False),
                                   "target_down": sum(t["target_down"] for t in mac),
                                   "target_up": sum(t["target_up"] for t in mac)}
    lmq = summary["liver_macrophage"]
    print("\nliver macrophage: %d questions, %d of %d draws complete (shown %d of %d, not shown %d of %d); "
          "target listed down in %d and up in %d of the complete draws" % (
              len(mac), lmq["complete"], lmq["draws"], lmq["complete_shown"], lmq["draws_shown"],
              lmq["complete_not_shown"], lmq["draws_not_shown"], lmq["target_down"], lmq["target_up"]))
    # how the draws that did not end look, per baseline: genes listed, distinct genes, repeats
    summary["unfinished"] = {}
    for bname in ("K562 pseudobulk", "liver macrophage"):
        dr = [d for k in kds if k["baseline"] == bname for d in k["result"]["draws"]]
        un = [d for d in dr if not d["finished"]]
        pt = [k["result"]["prompt_tokens"] for k in kds if k["baseline"] == bname]
        tb = [k["result"]["token_budget"] for k in kds if k["baseline"] == bname]
        summary["unfinished"][bname] = {
            "draws": len(dr), "unfinished": len(un),
            "prompt_tokens_min": min(pt), "prompt_tokens_max": max(pt),
            "token_budget_min": min(tb), "token_budget_max": max(tb),
            "mean_listed": round(float(np.mean([d["n_up"] + d["n_down"] for d in un])), 1) if un else None,
            "mean_distinct": round(float(np.mean([d["n_unique"] for d in un])), 1) if un else None,
            "mean_repeats": round(float(np.mean([d["n_repeated"] for d in un])), 1) if un else None}
        print("  %s: %d of %d draws did not end; these list %s genes on average, %s distinct, %s repeats" % (
            bname, len(un), len(dr), summary["unfinished"][bname]["mean_listed"],
            summary["unfinished"][bname]["mean_distinct"], summary["unfinished"][bname]["mean_repeats"]))

    # overlap of the answers on the K562 pseudobulk: first 100 genes listed down / up
    pb = [k for k in kds if k["baseline"] == "K562 pseudobulk"]
    # keyed by the knocked-down gene: two runs of one knockdown on this baseline (GBA1, 16 and 32 draws) are one knockdown
    draws = [(k["gene"], set(d["top_down"]), set(d["top_up"])) for k in pb for d in k["result"]["draws"] if d["finished"]]
    jac = lambda a, b: len(a & b) / len(a | b) if (a | b) else float("nan")
    acc = {("same", "down"): [], ("same", "up"): [], ("different", "down"): [], ("different", "up"): []}
    for (t1, d1, u1), (t2, d2, u2) in itertools.combinations(draws, 2):
        kind = "same" if t1 == t2 else "different"
        acc[(kind, "down")].append(jac(d1, d2))
        acc[(kind, "up")].append(jac(u1, u2))
    summary["overlap_first_100"] = {}
    with open(os.path.join(OUT, "knockdown_overlap.csv"), "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(["pair_of_complete_draws", "list", "pairs", "mean_jaccard", "median_jaccard"])
        print("\noverlap of the first 100 genes listed (Jaccard), K562 pseudobulk, %d complete draws:" % len(draws))
        for (kind, lst), v in acc.items():
            v = [x for x in v if x == x]
            m, md = (float(np.mean(v)), float(np.median(v))) if v else (float("nan"), float("nan"))
            w.writerow([kind + " knockdown", lst, len(v), "%.4f" % m, "%.4f" % md])
            summary["overlap_first_100"]["%s|%s" % (kind, lst)] = {"pairs": len(v), "mean": round(m, 4), "median": round(md, 4)}
            print("  %-9s knockdown, listed %-4s: %6d pairs, mean %.3f, median %.3f" % (kind, lst, len(v), m, md))

    # the same overlap per knockdown (pairs of complete draws of one knockdown), by whether the gene is shown
    shown_of = {t["gene"]: t["shown"] for t in table if t["baseline"] == "K562 pseudobulk"}
    perq = {}
    for (t1, d1, u1), (t2, d2, u2) in itertools.combinations(draws, 2):
        if t1 == t2:
            perq.setdefault(t1, {"down": [], "up": []})
            perq[t1]["down"].append(jac(d1, d2))
            perq[t1]["up"].append(jac(u1, u2))
    grp = {}
    for shown in (True, False):
        key = "shown" if shown else "not shown"
        grp[key] = {"questions_with_a_pair": 0, "per_question_mean_down": {}, "per_question_mean_up": {}}
        for t, v in sorted(perq.items()):
            if shown_of[t] is not shown:
                continue
            grp[key]["questions_with_a_pair"] += 1
            for lst in ("down", "up"):
                vv = [z for z in v[lst] if z == z]
                grp[key]["per_question_mean_" + lst][t] = round(float(np.mean(vv)), 4) if vv else None
        for lst in ("down", "up"):
            vals = [z for z in grp[key]["per_question_mean_" + lst].values() if z is not None]
            grp[key]["mean_of_questions_" + lst] = round(float(np.mean(vals)), 4) if vals else None
            grp[key]["min_" + lst] = min(vals) if vals else None
            grp[key]["max_" + lst] = max(vals) if vals else None
    for lst in ("down", "up"):
        a_, n_ = ([z for z in grp[k]["per_question_mean_" + lst].values() if z is not None] for k in ("shown", "not shown"))
        if a_ and n_:
            mwu = stats.mannwhitneyu(a_, n_, alternative="two-sided")
            grp["mann_whitney_p_" + lst] = float(mwu.pvalue)
    summary["overlap_same_knockdown_by_group"] = grp
    print("  same knockdown, per knockdown, listed down: shown %s (n %d), not shown %s (n %d), Mann-Whitney p = %.3g" % (
        grp["shown"]["mean_of_questions_down"], grp["shown"]["questions_with_a_pair"],
        grp["not shown"]["mean_of_questions_down"], grp["not shown"]["questions_with_a_pair"],
        grp.get("mann_whitney_p_down", float("nan"))))
    print("  same knockdown, per knockdown, listed up  : shown %s, not shown %s, Mann-Whitney p = %.3g" % (
        grp["shown"]["mean_of_questions_up"], grp["not shown"]["mean_of_questions_up"],
        grp.get("mann_whitney_p_up", float("nan"))))

    # the third read-out fixed in advance: the overlap between the answers to DIFFERENT knockdowns,
    # per knockdown (its complete draws against the complete draws of every other knockdown), by group
    perd = {}
    for (t1, d1, u1), (t2, d2, u2) in itertools.combinations(draws, 2):
        if t1 == t2:
            continue
        for t in (t1, t2):
            perd.setdefault(t, {"down": [], "up": []})
            perd[t]["down"].append(jac(d1, d2))
            perd[t]["up"].append(jac(u1, u2))
    grpd = {}
    for shown in (True, False):
        key = "shown" if shown else "not shown"
        grpd[key] = {"knockdowns": 0, "per_knockdown_mean_down": {}, "per_knockdown_mean_up": {}}
        for t, v in sorted(perd.items()):
            if shown_of[t] is not shown:
                continue
            grpd[key]["knockdowns"] += 1
            for lst in ("down", "up"):
                vv = [z for z in v[lst] if z == z]
                grpd[key]["per_knockdown_mean_" + lst][t] = round(float(np.mean(vv)), 4) if vv else None
        for lst in ("down", "up"):
            vals = [z for z in grpd[key]["per_knockdown_mean_" + lst].values() if z is not None]
            grpd[key]["mean_of_knockdowns_" + lst] = round(float(np.mean(vals)), 4) if vals else None
    for lst in ("down", "up"):
        a_, n_ = ([z for z in grpd[k]["per_knockdown_mean_" + lst].values() if z is not None] for k in ("shown", "not shown"))
        if a_ and n_:
            grpd["mann_whitney_p_" + lst] = float(stats.mannwhitneyu(a_, n_, alternative="two-sided").pvalue)
    summary["overlap_different_knockdowns_by_group"] = grpd
    for lst in ("down", "up"):
        print("  different knockdowns, per knockdown, listed %-4s: shown %s (n %d), not shown %s (n %d), Mann-Whitney p = %.3g" % (
            lst, grpd["shown"]["mean_of_knockdowns_" + lst], grpd["shown"]["knockdowns"],
            grpd["not shown"]["mean_of_knockdowns_" + lst], grpd["not shown"]["knockdowns"],
            grpd.get("mann_whitney_p_" + lst, float("nan"))))

    # genes the answers have in common whatever was knocked down
    ntag = len({t for t, _, _ in draws})
    with open(os.path.join(OUT, "knockdown_common_genes.csv"), "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(["list", "gene", "complete_draws_listing_it_in_first_100", "of_complete_draws", "knockdowns_with_it", "of_knockdowns"])
        for lst, idx in (("down", 1), ("up", 2)):
            cnt, tg = {}, {}
            for d in draws:
                for g in d[idx]:
                    cnt[g] = cnt.get(g, 0) + 1
                    tg.setdefault(g, set()).add(d[0])
            top = sorted(cnt, key=lambda g: (-cnt[g], g))[:25]
            for g in top:
                w.writerow([lst, g, cnt[g], len(draws), len(tg[g]), ntag])
            print("  most often in the first 100 listed %s: %s" % (lst, ", ".join(
                "%s %d" % (g, cnt[g]) for g in top[:8])))
            summary["common_" + lst] = [{"gene": g, "draws": cnt[g], "knockdowns": len(tg[g])} for g in top[:10]]
    summary["overlap_first_100"]["complete_draws"] = len(draws)
    summary["overlap_first_100"]["knockdowns"] = ntag

    # the Gaucher reference genes under every knockdown of pass 10 (its watch list stores these genes)
    truth = json.load(open(TRUTH))
    tg = [(g, p["expected"], p["source"]) for p in truth["pairs"] for g in p["genes"]]
    b = base["K562 pseudobulk"]
    for g, _, _ in tg:
        known(b, g, "ground_truth_gaucher.json")
    gau = {}
    with open(os.path.join(OUT, "gaucher_truth_counts.csv"), "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(["tag", "knocked_down", "gene", "expected", "source", "rank_k562_pseudobulk", "shown", "complete", "up", "down"])
        for k in pb:
            if k["folder"] != "pass10":
                continue
            ok = [d for d in k["result"]["draws"] if d["finished"]]
            right = wrong = listed = 0
            for g, exp, src in tg:
                nm = [named(d, g) for d in ok]
                if g not in b["rank"]:
                    # not on the K562 gene list: the reader cannot store it, as for a knocked-down gene (GBA1)
                    if any(x is not None for x in nm):
                        raise SystemExit("%s: %s is stored but not on the gene list" % (k["tag"], g))
                    w.writerow([k["tag"], k["gene"], g, exp, src, "", "not on the gene list", len(ok), "", ""])
                    continue
                if any(x is None for x in nm):
                    raise SystemExit("%s: %s not stored" % (k["tag"], g))
                up, down = sum("up" in x for x in nm), sum("down" in x for x in nm)
                w.writerow([k["tag"], k["gene"], g, exp, src, b["rank"].get(g, ""), g in b["source"], len(ok), up, down])
                listed += (up + down) > 0
                e, o = (up, down) if exp == "up" else (down, up)
                right += e > o
                wrong += o > e
            gau[k["tag"]] = {"knocked_down": k["gene"], "complete": len(ok), "truth_genes": len(tg),
                             "listed_in_a_complete_draw": listed, "expected_direction_more_often": right,
                             "other_direction_more_often": wrong}
    if gau:
        print("\nGaucher reference genes (%d) under each knockdown of pass 10, complete draws only:" % len(tg))
        for t, v in gau.items():
            print("  %-22s %-8s complete %2d  listed %2d  expected direction more often %2d  other %2d" % (
                t, v["knocked_down"], v["complete"], v["listed_in_a_complete_draw"],
                v["expected_direction_more_often"], v["other_direction_more_often"]))
    summary["gaucher_truth"] = gau
    summary["gaucher_truth_on_k562"] = {
        "genes": len(tg), "on_gene_list": sum(g in b["rank"] for g, _, _ in tg),
        "not_on_gene_list": sorted(g for g, _, _ in tg if g not in b["rank"]),
        "shown": sorted(g for g, _, _ in tg if g in b["source"])}
    summary["questions"] = [{c: t[c] for c in cols} for t in table]
    json.dump(summary, open(os.path.join(OUT, "knockdown_summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="recompute into a temporary folder and compare with single_gene/out/")
    ap.add_argument("--rebuild-baselines", action="store_true", help="write baseline_ranks.csv again from the model's files")
    a = ap.parse_args()
    kds = load_knockdowns()
    if a.rebuild_baselines:
        rebuild_baselines(kds)
        return
    stored = os.path.join(HERE, "out")
    if not a.check:
        os.makedirs(stored, exist_ok=True)
        score(kds, stored)
        print("\nwrote", stored)
        return
    with tempfile.TemporaryDirectory() as tmp:
        score(kds, tmp)
        same = [open(os.path.join(tmp, f), "rb").read() == open(os.path.join(stored, f), "rb").read() for f in TABLES]
    for f, s in zip(TABLES, same):
        print("%-28s %s" % (f, "same" if s else "DIFFERENT"))
    print("\n%d of %d tables reproduced" % (sum(same), len(TABLES)))
    if not all(same):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
