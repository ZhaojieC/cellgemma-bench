"""Command line: python -m cgread {ask,report,shown,benchmark,score} ...

  ask        ask the model one question many times (needs a GPU and the model weights)
  report     read a stored result for chosen genes (no GPU)
  shown      is a gene among the 1000 genes the prompt shows? (no GPU)
  benchmark  ask the questions of benchmark/questions.json (needs a GPU)
  score      score a folder of results against the verified directions (no GPU)
"""

import argparse
import json
import os
import sys

from . import read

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

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
