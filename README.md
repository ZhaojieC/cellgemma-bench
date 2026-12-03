# cellgemma-bench

Code, stored answers and a small benchmark for the paper

> Z. Chai and G. E. Karniadakis, *Auditing CellGemma: An Independent Evaluation of a
> Cell-Response Language Model* (2026).

[CellGemma](https://huggingface.co/google/cellgemma-e4b) is a language model that is given a cell
as text and writes, as text, which genes go up and which go down after a knockdown, a cytokine or
a drug. This repository is about how to read what it writes. It gives you three things:

1. every answer behind the paper, and one command that recomputes the paper's numbers from them;
2. a small tool, `cgread`, that asks the model your own question the way the paper does;
3. the questions and the literature directions we scored against, so that another model or a
   later version of this one can be put through the same test.

## One command, no GPU

```
pip install numpy
python reproduce.py
```

It reads `results/` (34 questions, 16 draws each, and four timing runs), prints the tables of
the paper and ends with

```
24 of 24 headline numbers reproduced
```

## Why one answer is not a prediction

The model samples its answer, so the same question gives a different list each time. Three
things follow, and the tool handles each.

- **Some answers never end.** The model keeps listing genes until the context window is full.
  The lengths of the two lists are inputs of the decoder, so a cut answer decodes to wrong
  numbers. `cgread` keeps only the answers the model ended itself and tells you how many it set
  aside. On our monocyte baseline 42 of 192 answers ended.
- **Two answers to one question disagree.** In sixteen answers to the *CD47* knockdown, *CD47*
  itself is listed as going up in six and as going down in nine. `cgread` reports "listed up in
  k of n, listed down in m of n" next to the mean. One answer can list a gene both ways, so do
  not add the two counts.
- **A gene the answer does not list still gets a number.** It is the average change of the data
  set, the same whatever you asked. `cgread` prints that average beside every gene, so that you
  can tell a prediction from the default.

And one thing to check before asking at all: the prompt shows the model only the 1000 most
expressed genes of your cell. A gene further down is invisible to it.

## Ask your own question

You need the weights of `google/cellgemma-e4b` (Apache 2.0, about 16 GB) and one GPU. Sixteen
draws take about twenty minutes on an L40S or an H100. A 24 GB card needs `--batch 2` and
takes about forty minutes.

```
pip install -r requirements.txt

# is the gene among the genes the model is shown?  (no GPU)
python -m cgread shown --dataset k562 --baseline pool --genes MYC,BCL11A,HBG1

# ask sixteen times and read the answers
python -m cgread ask --dataset k562 --baseline pool --knockdown MYC \
       --genes PSAP,CD47 --out my_results/myc.json

# read a stored result again, for these or other genes  (no GPU)
python -m cgread report my_results/myc.json --genes MYC,PSAP
```

The report looks like this (the *CD47* knockdown of the paper):

```
c_cd47_k562  (k562, baseline cell:0)
  complete draws 15 of 16; prompt 4379 tokens, room for the answer 12005
  gene       listed up listed down   both  not listed       mean +- sd data-set average  reading
  CD47            6/15        9/15      2        2/15    -0.22 +- 0.26           -0.010  both ways (up in 6, down in 9): no direction
  SIRPA           0/15        0/15      0       15/15    +0.00 +- 0.00           +0.005  not listed
  PSAP           11/15        0/15      0        4/15    +0.28 +- 0.19           +0.177  up
```

Options of `ask`:

- `--dataset` names one of the decoders distributed with the model (`k562`, `parse`, `tahoe`, ...).
- `--baseline` is the cell before the change:
  `cell:0` is a control cell distributed with the model (what the model card's example uses),
  `pool` pools the distributed control cells, and
  `file:<path.json>:<profile>:<total>` is a baseline of your own, as raw pseudobulk counts
  (format of `data/monocyte_baseline.json`). The model distributes baseline cells for two of its
  thirteen data sets only, so for most questions you will need your own.
- `--knockdown GENE` or `--cytokine GENE` take the description of the gene from the knowledge
  graph sentences distributed with the model. `--text` takes any perturbation text, for example a
  drug with its SMILES string.
- `--draws` (16), `--temperature` (0.7) and `--context` (16384) are the settings of the paper.

## The benchmark

`benchmark/questions.json` holds the 34 questions of the paper. `benchmark/ground_truth.json`
holds 16 entries (20 question and gene pairs) whose direction a primary source reports in the
stated human cells, each with its reference. Pairs without such a source are left out and not scored.

```
python -m cgread benchmark --out my_results/run1        # GPU, several hours for all 34
python -m cgread score my_results/run1                  # no GPU
python -m cgread score results/pass4                    # our answers: agrees in 6 of 12 pairs
```

A pair is scored on what the complete answers list, not on the decoded number. It agrees when
more complete answers list the gene in the expected direction than against it.

## What is in a result file

One JSON file per question: the perturbation text, the number of prompt tokens and the room left
for the answer, and for every draw whether the model ended it (`finished`), the lengths of its
lists, how many genes it repeated or listed both ways, and what it says about each watched gene.
Files written by this package also hold the full up and down lists of every draw. The files in
`results/` come from the scripts the paper was made with; they hold the first hundred genes of
each list and the watched genes.

## Files

```
reproduce.py                 the numbers of the paper from results/, no GPU
cgread/model.py              prompt, generation, decoder call, one question asked many times
cgread/read.py               reading rules: complete draws, listed up and down, scoring
cgread/decoder.py            the decoder network of the model card
benchmark/                   the questions and the literature directions
results/pass3 ... pass6      every draw of every question of the paper
results/gpu                  the same question timed on four kinds of GPU
data/monocyte_baseline.json  pseudobulk of 4292 classical monocytes of four healthy donors
tools/                       how that baseline was built
tests/test_prompts.py        the prompts built here match the stored results (tokenizer only)
```

## Licences and sources

The code is under the Apache License 2.0. The decoder class and the prompt format follow the
model card of `google/cellgemma-e4b`, which is Apache 2.0 as well. The model weights are not in
this repository.

`data/monocyte_baseline.json` is derived from the PBMC atlas of Lee *et al.*, Science Immunology
5, eabd1554 (2020), as curated and distributed by CZ CELLxGENE Discover under CC BY 4.0. The
stored answers in `results/` are released under CC BY 4.0.

## Cite

Our paper is not online yet. Until it is, please cite the model this repository is about:

> E. Wang, P. Mahmoudieh, W. Zhou, D. Zhu, *et al.*, *Predicting Transcriptional Responses to
> Diverse Perturbations with CellGemma*, technical report, Google DeepMind, 1 December 2026.
> Model: https://huggingface.co/google/cellgemma-e4b

and link to this repository. The reference of our paper will be added here when it is online.
