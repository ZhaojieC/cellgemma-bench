# cellgemma-bench

**How often does CellGemma report a decrease in the gene that was knocked down?**
We tested 53 targets in a K562 pseudobulk profile. CellGemma reported a decrease in most completed
responses for 17 of 23 targets listed in the baseline prompt and 3 of 30 targets absent
from that list. [See how incomplete responses are counted](single_gene/README.md#reading-the-denominators).

[**Asking the Cell-Response Language Model CellGemma: Prompt Coverage, Specificity and Inference Cost**](https://doi.org/10.64898/2026.12.11.773294)

Zhaojie Chai and George Em Karniadakis · bioRxiv preprint · 14 December 2026

[Reproduce the tables](single_gene/README.md) · [Inference cost](single_gene/README.md#what-a-question-costs) · [BibTeX](CellGemma.bib) · [Citation and model credit](#cite)

## Reproduce the bioRxiv results without a GPU

From the repository root, use the stored responses to check the tables and the reported
inference costs. You do not need the model weights or a model account.

```bash
python -m pip install numpy scipy
python single_gene/score_knockdowns.py --check
python single_gene/cost.py --check
```

The checks should finish with `5 of 5 tables reproduced` and `36 of 36 numbers reproduced`.
The [single-gene guide](single_gene/README.md) also covers specificity and the name test.

## Companion study and benchmark

*Auditing CellGemma: An Independent Evaluation of a Cell-Response Language Model*
is a separate manuscript in preparation by Zhaojie Chai and George Em Karniadakis.
The benchmark sections below refer to that study.

[CellGemma](https://huggingface.co/google/cellgemma-e4b) is a language model that is given a cell
as text and writes, as text, which genes go up and which go down after a knockdown, a cytokine or
a drug. This repository is about how to read what it writes. The companion audit includes the following resources.

1. Every answer from the audit and a command that reproduces its headline numbers.
2. A small tool, `cgread`, that asks the model your own question using the audit settings.
3. The questions and the literature directions we scored against, and a scorer that takes a plain
   table, so that another model or a later version of this one can be put through the same test.

### Reproduce the companion audit without a GPU

```
pip install numpy
python reproduce.py
```

It reads `results/` (39 questions, 16 draws each, and four timing runs), checks the audit tables
and ends with

```
32 of 32 headline numbers reproduced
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
expressed genes of your cell. A gene further down is never read from your cell.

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

The report looks like this (the *CD47* knockdown in the audit):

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
- `--draws` (16), `--temperature` (0.7) and `--context` (16384) are the settings of the audit.

## The benchmark

`benchmark/questions.json` holds the 34 questions of the audit. `benchmark/ground_truth.json`
holds 16 entries (20 question and gene pairs) whose direction a primary source reports in the
stated human cells, each with its reference. Pairs without such a source are left out and not scored.

```
python -m cgread benchmark --out my_results/run1        # GPU, several hours for all 34
python -m cgread score my_results/run1                  # no GPU
python -m cgread score results/pass4                    # our answers: agrees in 6 of 12 pairs
```

A pair is scored on what the complete answers list, not on the decoded number. It agrees when
more complete answers list the gene in the expected direction than against it. A pair whose
source found no change agrees when no complete answer lists the gene.

## Score another model

The questions and the directions in `benchmark/` do not depend on CellGemma. Any model that says
which way a perturbation moves a gene can be scored on them. The nine questions are

- five cytokines (IFNG, TNF, IL10, IL6 and IL4) added to human classical monocytes, with our
  baseline of 4292 cells in `data/monocyte_baseline.json`;
- four knockdowns (BCL11A, ZBTB7A, KLF1 and GATA1) in K562 cells.

Write the answers of your model as a table with one row per question and gene. The names are
those of `benchmark/ground_truth.json`.

```
question,gene,up,down,n
IFNG on monocytes,CD163,0,1,1
KLF1 knockdown,HBG1,4,0,6
```

`n` is the number of answers your model gave. `up` and `down` count the answers that list or
predict the gene going up and going down. A model that gives one answer per question has n = 1.
A model that gives a number per gene can write a column `change` in place of the three counts.
Its sign is the direction, and with `--none-below 0.05` a change smaller than 0.05 in size counts
as no change. Then

```
python -m cgread score-csv my_model.csv                 # no GPU, no numpy
```

prints every pair with the call on your table and, beside it, the call of the data-set average.
That average is the change CellGemma gives a gene its answer does not list (Eq. 1 of the audit);
the CellGemma report calls it the mean-shift baseline. It needs no model, and it is the reference
a model should beat. It always predicts some change, so it is scored only on pairs with a
direction. To compare with the average change of your own training data instead, give a table
with the columns question, gene and change as `--reference`.

The last lines also give the score of a table that says "up" for every pair. Of the 20 pairs,
13 are expected up, 6 down and 1 unchanged, so that constant agrees in 13 of 20. Twenty pairs
with this balance cannot rank models yet; a model should beat both the constant and the
data-set average. Thanks to @alex00010 for pointing this out (#1).

`benchmark/cellgemma_answers.csv` holds our own answers in this form, written by

```
python -m cgread export results/pass4 results/pass5 --out benchmark/cellgemma_answers.csv
```

On the twelve monocyte pairs CellGemma agrees in 6 and the data-set average in 6 of the 11 with
a direction. On the eight fetal globin pairs CellGemma agrees in 5 and the average in 2. The constant "up" agrees in 13 of the 20.
`benchmark/dataset_average.csv` is the default reference.

## Baselines that need no model

```
python -m cgread baselines                                        # no GPU, no numpy
python -m cgread baselines --table benchmark/cellgemma_answers.csv
```

The first command scores every baseline in `cgread/baselines.py` on the 20 pairs; the second adds
a table and compares it with each, by an exact two-sided McNemar test on the pairs where exactly
one of the two is right. Today:

```
baseline                 agrees of which dir.  what it does
constant "up"             13/20       13/19   always "up"
constant "down"            6/20        6/19   always "down"
data-set average           8/20        8/19   sign of the average change of the training data
gene neighbour            10/20       10/19   majority of the other pairs about the same gene, leave-one-out
linear on the average     13/20       13/19   logistic on the data-set average, leave-one-out

cellgemma_answers.csv     11/20     scored on the same pairs
```

CellGemma's 11 of 20 is below two of the five baselines, both of which agree in 13, and McNemar
separates it from none of the five (p from 0.125 to 1.000). Twenty pairs cannot rank models.

The two fitted baselines are given the directions of the other 19 pairs and asked for the one left
out. They know the gene and not the perturbation: the data-set average is a property of the gene,
so all four cytokine questions about *CD163* carry the same +0.0249. That is why they are here.
They say how much of this benchmark can be answered without reading the question, and the linear
one lands exactly on the constant. A nearest-neighbour or linear model over perturbation space
would need the responses the model was trained on, which are not in this repository.

## What is in a result file

One JSON file per question: the perturbation text, the number of prompt tokens and the room left
for the answer, and for every draw whether the model ended it (`finished`), the lengths of its
lists, how many genes it repeated or listed both ways, and what it says about each watched gene.
Files written by this package also hold the full up and down lists of every draw. The files in
`results/` come from the audit scripts. They hold the first hundred genes of
each list and the watched genes.

## Files

```
reproduce.py                 the audit results from results/, no GPU
cgread/model.py              prompt, generation, decoder call, one question asked many times
cgread/read.py               reading rules: complete draws, listed up and down, scoring
cgread/table.py              the table route: export our answers, score any model's table
cgread/baselines.py          the baselines that need no model, and the McNemar test
cgread/decoder.py            the decoder network of the model card
benchmark/                   the questions, the literature directions, our answers as a table
                             and the data-set average of each pair
results/pass3 ... pass7      stored responses for the audit
results/pass9 ... pass11     further responses used in the bioRxiv preprint
single_gene/                 preprint scoring, gene ranks, timing checks and tables
results/gpu                  the same question timed on four kinds of GPU
data/monocyte_baseline.json  pseudobulk of 4292 classical monocytes of four healthy donors
data/macrophage_baselines.json  pseudobulk of liver macrophages, Kupffer cells and spleen macrophages
tools/                       how that baseline was built
tests/test_prompts.py        the prompts built here match the stored results (tokenizer only)
tests/test_table.py          the table route (standard library only)
```

## Licences and sources

The code is under the Apache License 2.0. The decoder class and the prompt format follow the
model card of `google/cellgemma-e4b`, which is Apache 2.0 as well. The model weights are not in
this repository.

`data/monocyte_baseline.json` is derived from the PBMC atlas of Lee *et al.*, Science Immunology
5, eabd1554 (2020), as curated and distributed by CZ CELLxGENE Discover under CC BY 4.0. The
stored answers in `results/` are released under CC BY 4.0. The answers in `results/pass7` were
given on a profile of PBS-treated CD14 monocytes formed from the processed Parse file that the Arc
Institute publishes (`arcinstitute/State-Parse-Filtered` on Hugging Face, CC BY-NC 4.0). That
profile is not in this repository.

`data/macrophage_baselines.json` is derived from the liver data of Andrews *et al.*, Journal of
Hepatology 80, 730 (2024) and the spleen data of Madissoon *et al.*, Genome Biology 21, 1 (2019),
as curated and distributed by CZ CELLxGENE Discover under CC BY 4.0. The sources of the files in
`single_gene/` are listed in its README.

## Cite

If you build on the single-gene study, its stored responses or its analyses, please cite the [preprint](https://doi.org/10.64898/2026.12.11.773294). [BibTeX](CellGemma.bib)

> Z. Chai and G. E. Karniadakis, *Asking the Cell-Response Language Model CellGemma: Prompt
> Coverage, Specificity and Inference Cost*, bioRxiv 2026.12.11.773294 (2026).
> https://doi.org/10.64898/2026.12.11.773294

If your work uses CellGemma, please also credit the original model.

> E. Wang, P. Mahmoudieh, W. Zhou, D. Zhu, *et al.*, *Predicting Transcriptional Responses to
> Diverse Perturbations with CellGemma*, technical report, Google DeepMind, 1 December 2026.
> Model: https://huggingface.co/google/cellgemma-e4b

*Auditing CellGemma*, the first paper, is in preparation. Its reference will be added here when it
is online.
