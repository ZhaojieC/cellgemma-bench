"""Read stored answers. No GPU and no model are needed here, only the result files.

The rules, which are the point of the paper:

  - Only draws the model ended itself count ("complete"). The cut ones are counted and set aside.
  - A gene is reported by what the answers LIST: up in k of n, down in m of n. One draw can list
    a gene both ways, so k + m can exceed the number of draws that list it. Never add the two.
  - A gene no draw lists has only the average change of the data set. That number is the same
    whatever was asked and is not a prediction.
"""

import glob
import json
import os


def load(path):
    """One result file, or every *.json of a folder as {tag: result}."""
    if os.path.isdir(path):
        return {os.path.basename(f)[:-5]: json.load(open(f))
                for f in sorted(glob.glob(os.path.join(path, "*.json")))}
    return json.load(open(path))


def complete(result):
    return [d for d in result["draws"] if d["finished"]]


def named(draw, gene):
    """'up', 'down', 'updown' or '' for one draw. Uses the full lists when the file has them and
    the stored watch entry otherwise."""
    if "up" in draw and "down" in draw:
        return ("up" if gene in draw["up"] else "") + ("down" if gene in draw["down"] else "")
    if gene in draw.get("watch", {}):
        return draw["watch"][gene]["named"]
    raise KeyError("%s was not stored for this draw; ask again with it in --genes" % gene)


def read_gene(results, gene):
    """What a set of results says about one gene. `results` is one result or a list of results of
    the same question (for example the same question on several baselines)."""
    if isinstance(results, dict):
        results = [results]
    gene = gene.upper()
    out = {"gene": gene, "draws": 0, "complete": 0, "up": 0, "down": 0, "both": 0, "not_listed": 0}
    for r in results:
        out["draws"] += r["n_draws"]
        for d in complete(r):
            n = named(d, gene)
            out["complete"] += 1
            out["up"] += "up" in n
            out["down"] += "down" in n
            out["both"] += n == "updown"
            out["not_listed"] += n == ""
    w = results[0]["summary_over_finished_draws"].get("watch", {}).get(gene) if len(results) == 1 else None
    if w:
        out.update(mean=w["mean"], sd=w["sd"], dataset_average=w["fallback"], baseline=w["control"])
    rank = results[0].get("rank_in_baseline", {}).get(gene)
    if rank is not None:
        out["rank_in_baseline"] = rank
    out["call"] = call(out["up"], out["down"], out["complete"])
    return out


def call(up, down, n_complete):
    """A plain reading of the counts. It is deliberately coarse."""
    if n_complete == 0:
        return "no complete draw"
    if up == 0 and down == 0:
        return "not listed"
    if up and down:
        return "both ways (up in %d, down in %d): no direction" % (up, down)
    return "up" if up else "down"


def score(up, down, expected):
    """Compare the lists with a direction from a primary source ('up', 'down' or 'none')."""
    if expected == "none":
        return "agrees" if up == 0 and down == 0 else "disagrees"
    if up == down:
        return "not listed" if up == 0 else "both ways"
    return "agrees" if (expected == "up") == (up > down) else "disagrees"


def format_report(result, genes):
    lines = [
        "%s  (%s, baseline %s)" % (result["tag"], result["dataset"], result.get("baseline", "cell:0")),
        "  complete draws %d of %d; prompt %d tokens, room for the answer %d"
        % (result["n_finished"], result["n_draws"], result["prompt_tokens"], result["token_budget"]),
        "  %-10s %9s %11s %6s %11s %16s %16s  %s"
        % ("gene", "listed up", "listed down", "both", "not listed", "mean +- sd", "data-set average", "reading"),
    ]
    for g in genes:
        try:
            r = read_gene(result, g)
        except KeyError as e:
            lines.append("  %-10s %s" % (g, e.args[0]))
            continue
        ms = "%+.2f +- %.2f" % (r["mean"], r["sd"]) if "mean" in r else "--"
        av = "%+.3f" % r["dataset_average"] if "dataset_average" in r else "--"
        note = r["call"]
        if r.get("rank_in_baseline") and r["rank_in_baseline"] > 1000:
            note += " (rank %d: not shown in the prompt)" % r["rank_in_baseline"]
        elif "rank_in_baseline" in r and r["rank_in_baseline"] is None:
            note += " (not expressed in the baseline: not shown in the prompt)"
        lines.append("  %-10s %6d/%-2d %8d/%-2d %6d %8d/%-2d %16s %16s  %s" % (
            g, r["up"], r["complete"], r["down"], r["complete"], r["both"],
            r["not_listed"], r["complete"], ms, av, note))
    return "\n".join(lines)
