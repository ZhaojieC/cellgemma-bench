"""Command line: python -m cgread {ask,report,shown,benchmark,score,export,score-csv,baselines} ...

  ask        ask the model one question many times (needs a GPU and the model weights)
  report     read a stored result for chosen genes (no GPU)
  shown      is a gene among the 1000 genes the prompt shows? (no GPU)
  benchmark  ask the questions of benchmark/questions.json (needs a GPU)
  score      score a folder of results against the verified directions (no GPU)
  export     write stored results as a table of counts per question and gene (no GPU)
  score-csv  score such a table from any model, beside the data-set average (no GPU)
  baselines  score every baseline that needs no model, and compare a table with each (no GPU)
"""

import argparse
import json
import os
import sys

from . import baselines, read, table

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _perturbation(reader, a):
    if a.knockdown:
        return reader.knockdown(a.knockdown.upper()), [a.knockdown.upper()]
    if a.cytokine:
        return reader.cytokine(a.cytokine.upper()), []
    if a.text:
        return a.text.replace("\\n", "\n"), []
    sys.exit("give one of --knockdown GENE, --cytokine GENE or --text '...'")


def cmd_ask(a):
    from .model import Reader

    reader = Reader(context=a.context, allow_cpu=a.allow_cpu)
    text, own = _perturbation(reader, a)
    genes = own + [g.upper() for g in a.genes.split(",") if g]
    tag = a.tag or os.path.splitext(os.path.basename(a.out))[0]
    result = reader.ask(text, a.dataset, a.baseline, a.draws, a.batch, a.temperature, genes, tag)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    print(read.format_report(result, genes))
    print("saved", a.out)


def cmd_report(a):
    for path in a.results:
        r = read.load(path)
        for res in (r.values() if "draws" not in r else [r]):
            genes = [g.upper() for g in a.genes.split(",") if g] or sorted(
                res["summary_over_finished_draws"].get("watch", {}))
            print(read.format_report(res, genes) + "\n")


def cmd_shown(a):
    from .model import Reader, rank_in_baseline

    reader = Reader(tokenizer_only=True)
    base = reader.baseline(a.dataset, a.baseline)
    ranks = rank_in_baseline(base)
    print("baseline %s on the genes of the %s decoder: %d genes, %d expressed; the prompt shows ranks 1-1000"
          % (base.label, a.dataset, len(base.genes), len(ranks)))
    for g in [g.upper() for g in a.genes.split(",") if g]:
        if g not in base.index:
            print("  %-10s not a gene of this decoder" % g)
        elif g not in ranks:
            print("  %-10s not expressed in this baseline: NOT shown" % g)
        else:
            print("  %-10s rank %5d: %s" % (g, ranks[g], "shown" if ranks[g] <= 1000 else "NOT shown"))


def cmd_benchmark(a):
    from .model import Reader

    spec = json.load(open(a.questions))
    reader = Reader(context=a.context, allow_cpu=a.allow_cpu)
    os.makedirs(a.out, exist_ok=True)
    for q in spec["questions"]:
        if a.only and q["tag"] not in a.only.split(","):
            continue
        path = os.path.join(a.out, q["tag"] + ".json")
        if os.path.exists(path):
            print("have", path)
            continue
        if q["kind"] == "knockdown":
            text = reader.knockdown(q["target"])
        elif q["kind"] == "cytokine":
            text = reader.cytokine(q["target"])
        else:
            text = q["text"]
        baseline = q["baseline"].replace("file:data/", "file:" + os.path.join(HERE, "data") + "/")
        result = reader.ask(text, q["dataset"], baseline, a.draws, a.batch,
                            q.get("temperature", 0.7), spec["watch"], q["tag"])
        json.dump(result, open(path, "w"), indent=1)
        print("saved", path, flush=True)


def cmd_score(a):
    gt = json.load(open(a.truth))
    results = read.load(a.results)
    agree = scored = 0
    print("%-22s %-8s %-9s %9s %10s %12s  %s"
          % ("question", "gene", "expected", "complete", "listed up", "listed down", "call"))
    for row in gt["pairs"]:
        tags = [t for t in row["tags"] if t in results]
        if not tags:
            continue
        for gene in row["genes"]:
            r = read.read_gene([results[t] for t in tags], gene)
            c = read.score(r["up"], r["down"], row["expected"])
            scored += 1
            agree += c == "agrees"
            print("%-22s %-8s %-9s %9d %10d %12d  %s"
                  % (row["question"], gene, row["expected"], r["complete"], r["up"], r["down"], c))
    print("agrees in %d of %d pairs" % (agree, scored))


def _load_many(paths):
    out = {}
    for path in paths:
        r = read.load(path)
        out.update({r["tag"]: r} if "draws" in r else r)
    return out


def cmd_export(a):
    rows = table.export(_load_many(a.results), json.load(open(a.truth)))
    table.write(rows, a.out)
    print("wrote %d question and gene pairs to %s" % (len(rows), a.out))


def cmd_score_csv(a):
    truth = json.load(open(a.truth))
    tab = table.load(a.table, a.none_below)
    known = {(q, g) for q, g, _ in table.pairs(truth)}
    for key in sorted(set(tab) - known):
        print("not a pair of the benchmark, ignored: %s / %s" % key)
    ref = None if a.reference.lower() == "none" else table.load_reference(a.reference)
    rows, tot = table.score(tab, truth, ref)
    print(table.format_score(rows, tot, a.name or os.path.basename(a.table)))


def cmd_baselines(a):
    truth = json.load(open(a.truth))
    ref = None if a.reference.lower() == "none" else table.load_reference(a.reference)
    rows, _ = baselines.score(truth, ref)
    tab = table.load(a.table, a.none_below) if a.table else None
    print(baselines.format_baselines(rows, truth, tab,
                                     a.name or (os.path.basename(a.table) if a.table else "table")))


def main():
    p = argparse.ArgumentParser(prog="cgread", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ask")
    s.add_argument("--dataset", required=True, help="a decoder of the model, e.g. k562, parse, tahoe")
    s.add_argument("--baseline", default="cell:0", help="cell:<i>, pool, or file:<path.json>:<profile>:<total>")
    s.add_argument("--knockdown")
    s.add_argument("--cytokine")
    s.add_argument("--text")
    s.add_argument("--genes", default="", help="genes to report, comma separated")
    s.add_argument("--draws", type=int, default=16)
    s.add_argument("--batch", type=int, default=8, help="draws generated together; 2 fits a 24 GB card")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--context", type=int, default=16384)
    s.add_argument("--allow-cpu", action="store_true")
    s.add_argument("--tag")
    s.add_argument("--out", required=True)
    s.set_defaults(f=cmd_ask)

    s = sub.add_parser("report")
    s.add_argument("results", nargs="+", help="result files or folders")
    s.add_argument("--genes", default="")
    s.set_defaults(f=cmd_report)

    s = sub.add_parser("shown")
    s.add_argument("--dataset", required=True)
    s.add_argument("--baseline", default="cell:0")
    s.add_argument("--genes", required=True)
    s.set_defaults(f=cmd_shown)

    s = sub.add_parser("benchmark")
    s.add_argument("--questions", default=os.path.join(HERE, "benchmark", "questions.json"))
    s.add_argument("--out", required=True)
    s.add_argument("--only", default="", help="tags, comma separated")
    s.add_argument("--draws", type=int, default=16)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--context", type=int, default=16384)
    s.add_argument("--allow-cpu", action="store_true")
    s.set_defaults(f=cmd_benchmark)

    s = sub.add_parser("score")
    s.add_argument("results", help="a folder of result files")
    s.add_argument("--truth", default=os.path.join(HERE, "benchmark", "ground_truth.json"))
    s.set_defaults(f=cmd_score)

    s = sub.add_parser("export")
    s.add_argument("results", nargs="+", help="result files or folders")
    s.add_argument("--truth", default=os.path.join(HERE, "benchmark", "ground_truth.json"))
    s.add_argument("--out", required=True, help="the table to write (.csv)")
    s.set_defaults(f=cmd_export)

    s = sub.add_parser("baselines")
    s.add_argument("--table", help="a table to score beside the baselines, as score-csv takes it")
    s.add_argument("--truth", default=os.path.join(HERE, "benchmark", "ground_truth.json"))
    s.add_argument("--reference", default=os.path.join(HERE, "benchmark", "dataset_average.csv"),
                   help="question,gene,change of the training-data average; 'none' leaves out the "
                        "baselines that need it")
    s.add_argument("--none-below", type=float, default=0.0)
    s.add_argument("--name", help="what to call the table")
    s.set_defaults(f=cmd_baselines)

    s = sub.add_parser("score-csv")
    s.add_argument("table", help="question,gene,up,down,n or question,gene,change")
    s.add_argument("--truth", default=os.path.join(HERE, "benchmark", "ground_truth.json"))
    s.add_argument("--reference", default=os.path.join(HERE, "benchmark", "dataset_average.csv"),
                   help="question,gene,change of a reference; 'none' leaves it out")
    s.add_argument("--none-below", type=float, default=0.0,
                   help="with a change column: a smaller change in size counts as no change")
    s.add_argument("--name", help="what to call the table in the last line")
    s.set_defaults(f=cmd_score_csv)

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
