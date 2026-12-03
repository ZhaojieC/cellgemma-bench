"""Ask CellGemma one question many times and keep every draw.

The prompt, the generation call and the decoder follow the example of the model card of
google/cellgemma-e4b. Three things differ from it, each for a reason given in the paper:

  1. The answer is limited to what fits in the context window (context minus prompt).
  2. Every draw is judged on whether the model ended the answer itself. A draw that was cut off
     is kept in the file and left out of every average, because the lengths of its two lists are
     inputs of the decoder and both are wrong for a cut list.
  3. The question is asked many times (sixteen by default) and each draw is stored, so that a
     gene can be reported as "listed up in k of n and down in m of n" and not only as a mean.

This module needs torch and transformers. Reading stored results does not: see read.py.
"""

import json
import os
import time

import numpy as np

MODEL_ID = "google/cellgemma-e4b"
CONTEXT = 16384
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TASK_ONE_HOT = [0.0] * 7 + [1.0]


def hub_json(filename):
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- baselines
class Baseline:
    """A cell as the model is given it.

    genes    gene symbols, in the order of the decoder
    expr     log1p expression of the baseline cell
    mean     the average change of the data set, per gene (stored with the decoder)
    glob     max(0, expr + mean), the "Mean Global prediction" of the prompt
    """

    def __init__(self, genes, expr, mean, label):
        self.genes = genes
        self.expr = expr
        self.mean = mean
        self.glob = np.maximum(0.0, expr + mean)
        self.label = label
        self.index = {g: i for i, g in enumerate(genes)}


def _mean_vec(mean_deltas, genes):
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    return np.array([md[g] for g in genes], dtype=np.float32)


def distributed_cell(controls, mean_deltas, cell=0):
    """One of the control cells distributed with the model (the model card uses cell 0)."""
    genes = [g.upper() for g in controls["genes"]]
    expr = np.array(controls["cells"][cell]["expression"], dtype=np.float32)
    return Baseline(genes, expr, _mean_vec(mean_deltas, genes), "cell:%d" % cell)


def distributed_pool(controls, mean_deltas):
    """The distributed control cells pooled: mean in count space, then log1p."""
    genes = [g.upper() for g in controls["genes"]]
    cells = np.array([c["expression"] for c in controls["cells"]], dtype=np.float64)
    expr = np.log1p(np.expm1(cells).mean(axis=0)).astype(np.float32)
    return Baseline(genes, expr, _mean_vec(mean_deltas, genes), "pool")


def from_counts(profile_genes, counts, total, mean_deltas, label="file"):
    """A baseline of your own: raw pseudobulk counts, put on the gene list of a decoder.

    The counts are restricted to the genes of the decoder, scaled to `total` and log1p is taken.
    The total the decoder was trained with is not distributed with the model, so it is yours to
    choose; the order of the genes in the prompt does not depend on it, the decoded numbers do.
    """
    genes = [g.upper() for g in mean_deltas]
    by_gene = {}
    for g, c in zip(profile_genes, counts):
        by_gene[g.upper()] = by_gene.get(g.upper(), 0.0) + float(c)
    c = np.array([by_gene.get(g, 0.0) for g in genes], dtype=np.float64)
    expr = np.log1p(c * float(total) / c.sum()).astype(np.float32)
    return Baseline(genes, expr, _mean_vec(mean_deltas, genes), label)


def top_genes(v, genes, k=1000):
    return " ".join([genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:k])


def build_prompt(perturbation_text, baseline, k=1000):
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(baseline.expr, baseline.genes, k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline.glob, baseline.genes, k)}\n"
        "Target: "
    )


def chat(prompt):
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def rank_in_baseline(baseline):
    """Rank of every expressed gene in the baseline, 1 = most expressed. The prompt shows 1-1000."""
    order = [i for i in np.argsort(baseline.expr)[::-1] if baseline.expr[i] > 0]
    return {baseline.genes[i]: r + 1 for r, i in enumerate(order)}


def parse_genes(text, index):
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    return [g for g in up if g in index], [g for g in down if g in index]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 0.0


# ---------------------------------------------------------------- the model
class Reader:
    """Loads the tokenizer, the hub files and, unless tokenizer_only, the model."""

    def __init__(self, context=CONTEXT, tokenizer_only=False, allow_cpu=False):
        from transformers import AutoTokenizer

        self.context = context
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.controls = hub_json("controls_sample.json")
        self.kg = hub_json("kg_sentences.json")
        self.eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
        self.stop_ids = {self.tokenizer.eos_token_id, self.eot_id}
        self._decoders = {}
        self.model = None
        if tokenizer_only:
            return
        import torch
        from transformers import AutoModelForCausalLM

        t0 = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, device_map="auto", dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
        self.load_seconds = time.time() - t0
        device = next(self.model.parameters()).device
        print("device: %s, model load %.1f s" % (device, self.load_seconds), flush=True)
        # A driver older than the CUDA this torch was built for puts the model on the CPU without
        # an error. A run then takes hours and returns nothing, so stop here.
        if device.type != "cuda" and not allow_cpu:
            raise SystemExit(
                "the model is on %s, not on a GPU (torch %s, built for CUDA %s). Check the driver "
                "of this node, or pass allow_cpu." % (device, torch.__version__, torch.version.cuda)
            )

    # ---- what the model is distributed with
    def mean_deltas(self, dataset):
        return hub_json(f"decoders/{dataset}/mean_delta_global.json")

    def decoder(self, dataset):
        if dataset not in self._decoders:
            import safetensors.torch
            from huggingface_hub import hf_hub_download

            from .decoder import ExpressionDecoder

            cfg = hub_json(f"decoders/{dataset}/config.json")
            dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            weights = hf_hub_download(MODEL_ID, f"decoders/{dataset}/model.safetensors")
            dec.load_state_dict(safetensors.torch.load_file(weights))
            self._decoders[dataset] = dec.eval()
        return self._decoders[dataset]

    def baseline(self, dataset, spec="cell:0"):
        """spec: 'cell:<i>', 'pool', or 'file:<path.json>:<profile>:<total>'."""
        md = self.mean_deltas(dataset)
        if spec == "pool":
            return distributed_pool(self.controls[dataset], md)
        if spec.startswith("cell:"):
            return distributed_cell(self.controls[dataset], md, int(spec[5:]))
        if spec.startswith("file:"):
            path, profile, total = spec[5:].rsplit(":", 2)
            f = json.load(open(path))
            return from_counts(f["genes"], f["profiles"][profile]["counts"], total, md,
                               "%s|%s|%s" % (os.path.basename(path), profile, total))
        raise ValueError("baseline must be cell:<i>, pool or file:<path>:<profile>:<total>")

    def knockdown(self, gene):
        return f"Gene knockdown: {self.kg[gene].strip()}"

    def cytokine(self, gene):
        return self.kg[gene].strip()

    def prompt_tokens(self, prompt):
        ids = self.tokenizer(chat(prompt), return_tensors="pt", add_special_tokens=False)
        return int(ids["input_ids"].shape[1])

    # ---- generation
    def generate(self, prompt, n, temperature=0.7):
        """Draw n answers. Returns [(text, n_new_tokens, finished)], prompt tokens, budget."""
        import torch

        inputs = self.tokenizer(
            chat(prompt), return_tensors="pt", add_special_tokens=False
        ).to(self.model.device)
        cut = inputs["input_ids"].shape[1]
        budget = self.context - cut
        if budget < 512:
            raise RuntimeError(f"prompt of {cut} tokens leaves only {budget} for the answer")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=budget,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=n,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=list(self.stop_ids),
            )
        draws = []
        for row in outputs:
            new = row[cut:].tolist()
            end = next((i for i, t in enumerate(new) if t in self.stop_ids), None)
            finished = end is not None
            kept = new[:end] if finished else new
            text = self.tokenizer.decode(kept, skip_special_tokens=True).strip()
            draws.append((text, len(kept), finished))
        return draws, cut, budget

    def reconstruct(self, up, down, base, decoder):
        """The decoded change of every gene for one draw: listed genes get a number of their own,
        every other gene gets the average change of the data set."""
        import torch

        residual = np.zeros_like(base.glob)
        if up or down:
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    i = base.index[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + TASK_ONE_HOT)
                    ctrl_vals.append(base.glob[i])
                    idxs.append(i)
            with torch.no_grad():
                deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
            residual[idxs] = deltas.cpu().numpy().flatten()
        return base.glob + residual - base.expr

    def ask(self, perturbation_text, dataset, baseline="cell:0", draws=16, batch=8,
            temperature=0.7, watch=(), tag="question", log=print):
        """Ask one question `draws` times. Returns the result as a dict (see README, 'Result file')."""
        decoder = self.decoder(dataset)
        base = self.baseline(dataset, baseline) if isinstance(baseline, str) else baseline
        prompt = build_prompt(perturbation_text, base)
        watch = [g.upper() for g in watch if g.upper() in base.index]
        ranks = rank_in_baseline(base)

        per_draw, lfcs_ok, tops_ok = [], [], []
        t_start, drawn, cut, budget = time.time(), 0, None, None
        while drawn < draws:
            n = min(batch, draws - drawn)
            out, cut, budget = self.generate(prompt, n, temperature)
            for text, n_tok, finished in out:
                up, down = parse_genes(text, base.index)
                lfc = self.reconstruct(up, down, base, decoder)
                listed = up + down
                per_draw.append({
                    "finished": finished,
                    "new_tokens": n_tok,
                    "n_up": len(up),
                    "n_down": len(down),
                    "n_unique": len(set(listed)),
                    "n_repeated": len(listed) - len(set(listed)),
                    "both_up_and_down": len(set(up) & set(down)),
                    "top_up": up[:100],
                    "top_down": down[:100],
                    "up": up,
                    "down": down,
                    "watch": {
                        g: {"lfc": round(float(lfc[base.index[g]]), 4),
                            "named": ("up" if g in up else "") + ("down" if g in down else "")}
                        for g in watch
                    },
                })
                if finished:
                    lfcs_ok.append(lfc)
                    tops_ok.append(up[:25])
            drawn += n
            n_fin = sum(1 for d in per_draw if d["finished"])
            log(f"  {tag}: {drawn}/{draws} draws, {n_fin} ended by the model "
                f"(prompt {cut} tokens, room for the answer {budget})")

        n_ok = len(lfcs_ok)
        summary = {}
        if n_ok:
            m, s = np.mean(lfcs_ok, axis=0), np.std(lfcs_ok, axis=0)
            order = np.argsort(m)
            ok = [d for d in per_draw if d["finished"]]
            g_of = base.genes
            summary = {
                "top_mean_up": [[g_of[i], round(float(m[i]), 3), round(float(s[i]), 3)] for i in order[::-1][:40]],
                "top_mean_down": [[g_of[i], round(float(m[i]), 3), round(float(s[i]), 3)] for i in order[:40]],
                "watch": {
                    g: {
                        "mean": round(float(m[base.index[g]]), 4),
                        "sd": round(float(s[base.index[g]]), 4),
                        "fallback": round(float(base.glob[base.index[g]] - base.expr[base.index[g]]), 4),
                        "control": round(float(base.expr[base.index[g]]), 4),
                        "draws_up": sum(1 for d in ok if "up" in d["watch"][g]["named"]),
                        "draws_down": sum(1 for d in ok if "down" in d["watch"][g]["named"]),
                    }
                    for g in watch
                },
                "jaccard_top25_up_between_draws": [
                    round(jaccard(tops_ok[i], tops_ok[j]), 3)
                    for i in range(n_ok) for j in range(i + 1, n_ok)
                ],
            }
        return {
            "tag": tag,
            "dataset": dataset,
            "baseline": base.label,
            "perturbation": perturbation_text,
            "temperature": temperature,
            "context": self.context,
            "n_draws": draws,
            "n_finished": n_ok,
            "prompt_tokens": cut,
            "token_budget": budget,
            "seconds": round(time.time() - t_start, 1),
            "rank_in_baseline": {g: ranks.get(g) for g in watch},
            "summary_over_finished_draws": summary,
            "draws": per_draw,
        }
