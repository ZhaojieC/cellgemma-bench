"""Monocyte baseline for CellGemma from a public PBMC data set.

Source: CELLxGENE dataset 5e491a70-a1ea-4469-9ffa-9ddff0ec3910 (Lee et al., Sci. Immunol. 2020,
doi 10.1126/sciimmunol.abd1554; 10x 3' v3; 59,572 cells; healthy, COVID-19 and influenza donors).
We take the classical monocytes of the healthy donors only.

Following the model card (pseudobulk the raw counts, subset to the decoder's genes, library-size
normalise, log1p), this script stores the pseudobulk COUNTS on the gene list of the `parse`
decoder, pooled over donors and per donor. The normalisation total is applied at run time,
because the total used for the Parse data set is not distributed with the model.

Download the .h5ad from
https://datasets.cellxgene.cziscience.com/5e491a70-a1ea-4469-9ffa-9ddff0ec3910.h5ad
(CC BY 4.0) and give its path. Needs anndata. The result is data/monocyte_baseline.json, which
is already in this repository.
"""

import json
import os
import sys
import warnings

import anndata as ad
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) != 2:
    sys.exit("usage: build_monocyte_baseline.py <the .h5ad file of the data set>")
H5 = sys.argv[1]
OUT = os.path.join(HERE, "data", "monocyte_baseline.json")

sys.path.insert(0, HERE)
from cgread.model import hub_json  # noqa: E402

parse_genes = [g.upper() for g in hub_json("decoders/parse/mean_delta_global.json")]

a = ad.read_h5ad(H5)
x_check = a.X[:500].toarray()
if not np.allclose(x_check, np.round(x_check)):
    sys.exit("X is not raw counts")

names = np.array([str(s).upper() for s in a.var["feature_name"]])
sel = (a.obs["disease"] == "normal") & (a.obs["cell_type"] == "classical monocyte")
mono = a[sel.values]
print("healthy classical monocytes:", mono.n_obs, "from donors", sorted(mono.obs["donor_id"].unique()))

# column index in the data set for every parse gene (-1 if absent; duplicates summed)
col_of = {}
for j, n in enumerate(names):
    col_of.setdefault(n, []).append(j)
missing = [g for g in parse_genes if g not in col_of]
print("parse genes:", len(parse_genes), "missing in the data set:", len(missing))


def pseudobulk(sub):
    tot = np.asarray(sub.X.sum(axis=0)).ravel()
    return [float(sum(tot[j] for j in col_of[g])) if g in col_of else 0.0 for g in parse_genes]


out = {
    "source": "CELLxGENE 5e491a70-a1ea-4469-9ffa-9ddff0ec3910, Lee et al. 2020, doi 10.1126/sciimmunol.abd1554",
    "selection": "disease == normal and cell_type == classical monocyte",
    "genes": parse_genes,
    "missing_genes": missing,
    "profiles": {"pooled": {"n_cells": int(mono.n_obs), "counts": pseudobulk(mono)}},
}
for d in sorted(mono.obs["donor_id"].unique()):
    sub = mono[(mono.obs["donor_id"] == d).values]
    out["profiles"][f"donor_{d}"] = {"n_cells": int(sub.n_obs), "counts": pseudobulk(sub)}

json.dump(out, open(OUT, "w"))
for k, p in out["profiles"].items():
    c = np.array(p["counts"])
    top = [parse_genes[i] for i in np.argsort(c)[::-1][:12]]
    frac = {g: round(1e6 * c[parse_genes.index(g)] / c.sum(), 1) for g in ("SIRPA", "CD47", "MERTK", "CD36", "CD14", "LYZ", "HMOX1", "SLC40A1", "HBG1")}
    print(f"{k}: {p['n_cells']} cells, {c.sum():.0f} counts, genes>0 {int((c>0).sum())}; top {top}")
    print("   counts per million:", frac)
print("saved", OUT)
