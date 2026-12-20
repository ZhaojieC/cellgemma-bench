# Single-gene diseases

[Preprint](https://doi.org/10.64898/2026.12.11.773294) · [BibTeX](../CellGemma.bib) · [Stored tables](out/)

Stored responses, tables and scoring code for the bioRxiv preprint

> Z. Chai and G. E. Karniadakis, *Asking the Cell-Response Language Model CellGemma: Prompt
> Coverage, Specificity and Inference Cost*, bioRxiv 2026.12.11.773294 (2026).
> https://doi.org/10.64898/2026.12.11.773294

The paper asks CellGemma for the response to the knockdown of one gene. A knockdown lowers its
own gene. So the first thing to read in an answer is whether the knocked-down gene is listed as
lowered. The prompt shows the model the 1000 most expressed genes of the cell. The knockdowns are
split into genes that the prompt shows and genes that it does not.

## One command, no GPU

```
pip install numpy scipy
python single_gene/score_knockdowns.py --check
```

It reads every draw in `results/pass3`, `pass5`, `pass9`, `pass10` and `pass11`, prints the tables
and ends with

```
5 of 5 tables reproduced
```

Without `--check` the script writes the five tables into `single_gene/out/`. Three further
scripts read the same draws. The first two need `score_knockdowns.py` to have run first:

```
python single_gene/specificity.py      # the gene under the other knockdowns of the same baseline
python single_gene/score_nametest.py   # the name test of the edited prompts
python single_gene/cost.py             # what a question costs
```

The first two write four more files into `single_gene/out/`. The copies in this repository are the
ones the paper quotes, so `git diff --stat single_gene/out` stays empty when every script is run
again.

## Reading the denominators

To recover the 53 targets from the per-target CSV, select rows with
`baseline = K562 pseudobulk` and `on_gene_list = True`. This excludes the two
GBA1 records because that target is outside the K562 decoder’s output vocabulary.
The `shown` column records a separate property, whether a target appears in
the baseline prompt.

The K562 baseline list contained 23 of the 53 targets. Of those 23, 17 were reported
as decreased in a majority of completed responses. One target, RPL5, had no complete
response in 16 draws. The abstract counts all 23 targets. The console summary counts
only the 22 with a complete response, so it prints **17 of 22**.
For the 30 targets absent from the baseline list, both counts give **3 of 30**.

[Per-target counts](out/knockdown_scores.csv) · [Summary by baseline](out/knockdown_summary.json)

## What a question costs

`cost.py` prices the runs. Each record holds the generate time of the question and, per draw, the
tokens it decoded and whether the model ended it. One generate call returns a batch of draws and
runs until every draw in the batch has stopped, so a batch costs its longest draw:

```
steps = sum over batches of max(new_tokens + 1 if the draw ended itself) over the batch
```

```
python single_gene/cost.py             # the tables
python single_gene/cost.py --check     # every cost number of the paper
```

`--check` ends with

```
36 of 36 numbers reproduced
```

It reads `results/pass5`, `pass9`, `pass10` and `pass11` for the 83 questions of this paper, all
on one H100, and `results/gpu` for the four cards of the companion audit, repriced per decode step.
Time is linear in the decode steps with an R-squared of 0.997 and a slope of 44.95 ms per step,
so a
question costs the length of its answers and nothing else. The token budget of a question is what
the 16384-token context leaves after its prompt, 11470 to 12280 tokens here, and a draw that runs
to it holds its whole batch open to the end.

The number of draws decoded at a time is not stored in the records. It was 8 for every question
and for three of the four cards, and 2 on the 3090, the one card that cannot hold eight streams of
this context; `--batch` sets it. The seconds in each record are generate time alone. Loading the
model is in `results/gpu/model_load_seconds.json`.

## The answers

Every question was asked with the settings of the companion audit: temperature 0.7 and a context of
16384 tokens. Each has 16 draws. The second *GBA1* run has 32.

| folder | baseline | knockdowns |
| --- | --- | --- |
| `results/pass3` | one K562 control cell (cell 0 of the model card) | MYC, CD47, GATA1, KLF1, ZBTB7A, SIRPA, BCL11A, GBA1 |
| `results/pass5` | pseudobulk of the 100 K562 control cells | the same eight |
| `results/pass9` | the same K562 pseudobulk | RPS19, EPB41, PIEZO1, ANK1, KCNN4, HBB, SLC4A1 |
| `results/pass9` | liver macrophage profile (`*_livermac`) | LIPA, SLC40A1, CYBB, GLA, GBA1, SMPD1, NPC1 |
| `results/pass10` | the K562 pseudobulk | HBG2, TPI1, HSPA9, HK1, CYBB, LIPA, SLC40A1, GBA1 (32 draws) |
| `results/pass11` | the same K562 pseudobulk | 32 panel genes, 16 the prompt shows and 16 it does not (`k_*`) |
| `results/pass11` | the same K562 pseudobulk | the name test: the 21 knockdowns of passes 9 and 10 asked again with one edit to the gene lists (`n_*`) |

Passes 3 and 5 are the answers of the companion audit. The files of these passes do not store the
name of the baseline, so `python -m cgread report` prints its default label for them. The table
above is the record.

The 32 knockdowns of `results/pass11` were fixed before they were asked: the 16 shown genes are
the diagnostic-grade red-cell panel genes the prompt shows that had not been asked yet, and the
other 16 were drawn from the 49 it does not show with `random.Random(20261209).sample`.

- shown: GLRX5, HBG1, RPL5, RPL9, RPL11, RPL15, RPL17, RPL27, RPL31, RPL35A, RPS7, RPS10, RPS24,
  RPS26, RPS29, SBDS
- not shown: ABCG5, CUBN, DHFR, EPB42, GCLC, GPI, HBA1, HBD, LARS2, SEC23B, SLC19A2, SLC25A38,
  SPTA1, SPTB, TF, UMPS

The `n_*` records of the same folder are not plain knockdowns. Each carries an edited prompt under
`prompt_edit`, so `score_knockdowns.py` leaves them out and `score_nametest.py` reads them.

## Reading rules

- Only a draw that the model ended itself counts. A draw that ran to the token limit is kept in
  the file and left out of every count.
- Listed up and listed down are counted separately. They are never added.
- A gene that is not on the gene list of the K562 decoder cannot be stored by any answer. *GBA1*
  is such a gene. It is left out of the test on the knocked-down gene.
- Ranks come from a stable sort of the baseline, so a block of genes that share a value keeps the
  order of the model's own gene list. Many genes do share one: 6219 genes of the single cell take
  136 values. A gene whose value equals that of the last gene the prompt shows sits on the cut, and
  the tie rule alone decides whether the prompt shows it. The column `tie_at_cut` marks those
  genes, so none of them is silent.

## Files

```
score_knockdowns.py        the tables from the stored answers (numpy and scipy)
specificity.py             the knocked-down gene under the other knockdowns of the same baseline
score_nametest.py          the name test of the edited prompts
cost.py                    decode steps, the rate per step and the cost of one usable answer
baseline_ranks.csv         rank of every knocked-down gene and every reference gene in the three
                           baselines, whether the prompt shows it, and whether it sits on the cut
ground_truth_gaucher.json  27 genes with a direction measured in Gaucher patients, each with its
                           source
panel_gene_ranks.csv       rank of the 135 diagnostic-grade genes of three PanelApp panels in
                           seven baselines (0 = no counts; absent = not on the gene list)
panel_gene_summary.json    the panels, their versions and the counts per baseline
out/knockdown_scores.csv        one line per knockdown: rank, shown or not, complete draws, and
                                in how many of them the knocked-down gene is listed down or up
out/knockdown_summary.json      the groups, the tests and every number of the paper's result
                                sections
out/knockdown_overlap.csv       overlap of two answers to the same and to different knockdowns
out/knockdown_common_genes.csv  the genes most answers list whatever was knocked down
out/gaucher_truth_counts.csv    the reference genes under the GBA1 knockdown and under seven
                                other knockdowns
out/knockdown_specificity.csv   per knockdown: the fraction of its own draws that list the gene
                                down, and its fraction under every other knockdown
out/knockdown_specificity.json  the two groups, the Mann-Whitney tests and the specific genes
out/nametest_scores.csv         per knockdown: the fraction before and after the edit
out/nametest_summary.json       the two arms, the Fisher and the Wilcoxon test
```

`baseline_ranks.csv` can be built again from the files distributed with the model. This needs
`huggingface_hub` and access to `google/cellgemma-e4b`:

```
python single_gene/score_knockdowns.py --rebuild-baselines
```

The liver macrophage profile is in `data/macrophage_baselines.json`. It has the format of
`data/monocyte_baseline.json`, so it can be given to `python -m cgread ask` as a baseline of your
own.

## Sources

- Gene panels: Genomics England PanelApp, panels 518 (Rare anaemia, version 4.10), 1397 (Sickle
  cell, thalassaemia and other haemoglobinopathies, version 2.12) and 529 (Lysosomal storage
  disorder, version 3.11), genes with the green rating, read on 8 December 2026. Martin *et al.*,
  Nature Genetics 51, 1560 (2019).
- `data/macrophage_baselines.json`: summed raw counts of 2103 liver macrophages and 2378 Kupffer
  cells (Andrews *et al.*, Journal of Hepatology 80, 730 (2024)) and of 1035 spleen macrophages
  (Madissoon *et al.*, Genome Biology 21, 1 (2019)), on the gene list of the model's Parse
  decoder. Both data sets were taken from CZ CELLxGENE Discover, which distributes them under
  CC BY 4.0.
- The directions in `ground_truth_gaucher.json` come from Serfecz *et al.* (2021), Kramer *et al.*
  (2016), Inci *et al.* (2026), Boot *et al.* (2004) and Hollak *et al.* (1994). The file gives
  the DOI, the cells and the kind of evidence for each.
- The column "Parse CD14 monocytes" of `panel_gene_ranks.csv` holds ranks in a profile formed from
  the processed Parse file of the Arc Institute (`arcinstitute/State-Parse-Filtered`, CC BY-NC
  4.0). The profile itself is not in this repository.
