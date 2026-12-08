"""Baselines that need no model, scored on the benchmark the same way a table is.

Every baseline here answers each pair with a direction, so each one can be scored against
benchmark/ground_truth.json by the rule of `read.score`. Two kinds appear.

Constant baselines say the same thing everywhere. They are floors: 13 of the 20 pairs are
expected up, so "up" everywhere already agrees in 13.

Fitted baselines are given the directions of the other pairs and asked for the one left out
(leave-one-out), so their score is not read off the answer they were trained on. The only feature
of a pair stored in this repository is the data-set average of its gene, and that average does
not depend on the perturbation: all four cytokine questions about CD163 carry the same +0.0249.
A fitted baseline here therefore knows the gene and not the perturbation, which is the point of
including it: it says how much of the benchmark can be answered without reading the question.

A real nearest-neighbour or linear model over perturbation space would need the responses
CellGemma was trained on, which are not in this repository.
"""

import math

from . import read, table as table_mod

DIRECTIONS = ("up", "down")


def _counts(pairs):
    """{gene: {'up': n, 'down': m}} over pairs with a direction."""
    out = {}
    for q, g, exp in pairs:
        if exp in DIRECTIONS:
            out.setdefault(g, {"up": 0, "down": 0})[exp] += 1
    return out


def _majority(counts):
    """'up' or 'down' from {'up': n, 'down': m}; ties and emptiness give 'up' (the commoner one)."""
    if not counts or counts["up"] >= counts["down"]:
        return "up"
    return "down"


def constant(direction):
    """Say `direction` for every pair."""
    def f(pairs, i):
        return direction
    f.__doc__ = 'always "%s"' % direction
    return f


def dataset_average(reference):
    """The sign of the data-set average: the average change of the data CellGemma was trained on.

    It is the mean-shift baseline of the CellGemma report. It needs no model and no fitting."""
    def f(pairs, i):
        q, g, _ = pairs[i]
        x = reference.get((q, g))
        if x is None or x == 0:
            return None
        return "up" if x > 0 else "down"
    return f


def gene_neighbour(pairs_all):
    """Leave-one-out: the majority direction of the OTHER pairs about the same gene.

    The nearest neighbour of a pair, in the only feature this repository stores, is another pair
    about the same gene. Where the gene appears once, this falls back to the majority of all the
    other pairs."""
    def f(pairs, i):
        rest = [p for j, p in enumerate(pairs) if j != i]
        g = pairs[i][1]
        same = [p for p in rest if p[1] == g]
        counts = _counts(same or rest)
        return _majority(counts.get(g) if same else _global(counts))
    return f


def _global(counts):
    tot = {"up": 0, "down": 0}
    for c in counts.values():
        tot["up"] += c["up"]
        tot["down"] += c["down"]
    return tot


def linear_on_average(reference):
    """Leave-one-out logistic regression on one feature: the data-set average of the gene.

    Fitted on the other pairs with a direction, by plain gradient descent, and asked for the one
    left out. Because the feature does not depend on the perturbation, this can only learn a
    threshold on the average; it is here to show that such a threshold does not help."""
    def f(pairs, i):
        rows = [(reference.get((q, g)), exp) for j, (q, g, exp) in enumerate(pairs)
                if j != i and exp in DIRECTIONS and reference.get((q, g)) is not None]
        x = reference.get((pairs[i][0], pairs[i][1]))
        if not rows or x is None:
            return None
        w = b = 0.0
        for _ in range(4000):
            dw = db = 0.0
            for xi, exp in rows:
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, w * xi + b))))
                e = p - (1.0 if exp == "up" else 0.0)
                dw += e * xi
                db += e
            w -= 0.5 * dw / len(rows)
            b -= 0.5 * db / len(rows)
        return "up" if w * x + b > 0 else "down"
    return f


def build(truth, reference=None):
    """The baselines to score, in the order they are printed: [(name, note, f)]."""
    pairs = table_mod.pairs(truth)
    out = [('constant "up"', constant("up").__doc__, constant("up")),
           ('constant "down"', constant("down").__doc__, constant("down"))]
    if reference:
        out.append(("data-set average", "sign of the average change of the training data",
                    dataset_average(reference)))
    out.append(("gene neighbour", "majority of the other pairs about the same gene, leave-one-out",
                gene_neighbour(pairs)))
    if reference:
        out.append(("linear on the average", "logistic on the data-set average, leave-one-out",
                    linear_on_average(reference)))
    return out


def score(truth, reference=None, only=None):
    """Score every baseline. Returns [{name, note, calls, agrees, pairs, ...}] and the pairs."""
    pairs = table_mod.pairs(truth)
    keep = set(only) if only else None
    rows = []
    for name, note, f in build(truth, reference):
        if keep is not None and name not in keep:
            continue
        calls, agrees, directional, agrees_dir = {}, 0, 0, 0
        for i, (q, g, exp) in enumerate(pairs):
            d = f(pairs, i)
            calls[(q, g)] = d
            ok = d is not None and read.score(int(d == "up"), int(d == "down"), exp) == "agrees"
            agrees += ok
            if exp in DIRECTIONS:
                directional += 1
                agrees_dir += ok
        rows.append({"name": name, "note": note, "calls": calls, "agrees": agrees,
                     "pairs": len(pairs), "directional": directional, "agrees_directional": agrees_dir})
    return rows, pairs


def mcnemar(a, b):
    """Exact two-sided McNemar on two sets of right-or-wrong calls over the same pairs.

    `a` and `b` are {key: True if the call agrees}. Returns (b_only, a_only, p) where b_only
    counts the pairs only `a` got right. With no discordant pair the p-value is 1."""
    keys = set(a) & set(b)
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    lo = min(only_a, only_b)
    tail = sum(math.comb(n, k) for k in range(lo + 1)) / 2.0 ** n
    return only_a, only_b, min(1.0, 2.0 * tail)


def format_baselines(rows, truth, table=None, name="table"):
    lines = ["%-22s %8s %12s  %s" % ("baseline", "agrees", "of which dir.", "what it does")]
    for r in rows:
        lines.append("%-22s %5d/%-2d %8d/%-3d  %s"
                     % (r["name"], r["agrees"], r["pairs"], r["agrees_directional"],
                        r["directional"], r["note"]))
    if table is None:
        return "\n".join(lines)

    expected = {(q, g): exp for q, g, exp in table_mod.pairs(truth)}
    right = {}
    for (q, g), exp in expected.items():
        if (q, g) in table:
            up, down, n = table[(q, g)]
            right[(q, g)] = bool(n) and read.score(up, down, exp) == "agrees"
    lines.append("")
    lines.append("%-22s %5d/%-2d %28s" % (name, sum(right.values()), len(right), "scored on the same pairs"))
    lines.append("")
    lines.append("%-22s %6s %6s %8s  %s" % ("against", "it", name, "p", "exact two-sided McNemar"))
    for r in rows:
        base = {k: v is not None and read.score(int(v == "up"), int(v == "down"),
                                                expected[k]) == "agrees"
                for k, v in r["calls"].items() if k in right}
        only_base, only_tab, p = mcnemar(base, right)
        lines.append("%-22s %6d %6d %8.3f  %s" % (r["name"], only_base, only_tab, p,
                                                  "no difference shown" if p > 0.05 else "differ"))
    lines.append("")
    lines.append("The two counts are the pairs only that baseline got right and only %s did."
                 % name)
    return "\n".join(lines)
