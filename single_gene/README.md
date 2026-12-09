# Single-gene diseases

Stored answers, tables and the scoring script for the second paper

> Z. Chai and G. E. Karniadakis, *Asking a Cell-Response Language Model about Single-Gene
> Diseases* (2026).

The paper asks CellGemma for the response to the knockdown of one gene. A knockdown lowers its
own gene. So the first thing to read in an answer is whether the knocked-down gene is listed as
lowered. The prompt shows the model the 1000 most expressed genes of the cell. The knockdowns are
split into genes that the prompt shows and genes that it does not.

## One command, no GPU

```
pip install numpy scipy
python single_gene/score_knockdowns.py --check
```

It reads every draw in `results/pass3`, `pass5`, `pass9` and `pass10`, prints the tables and ends
with

```
5 of 5 tables reproduced
```

Without `--check` the script writes the five tables into `single_gene/out/`.

## The answers

Every question was asked with the settings of the first paper: temperature 0.7 and a context of
16384 tokens. Each has 16 draws. The second *GBA1* run has 32.

| folder | baseline | knockdowns |
| --- | --- | --- |
| `results/pass3` | one K562 control cell (cell 0 of the model card) | MYC, CD47, GATA1, KLF1, ZBTB7A, SIRPA, BCL11A, GBA1 |
| `results/pass5` | pseudobulk of the 100 K562 control cells | the same eight |
| `results/pass9` | the same K562 pseudobulk | RPS19, EPB41, PIEZO1, ANK1, KCNN4, HBB, SLC4A1 |
| `results/pass9` | liver macrophage profile (`*_livermac`) | LIPA, SLC40A1, CYBB, GLA, GBA1, SMPD1, NPC1 |
| `results/pass10` | the K562 pseudobulk | HBG2, TPI1, HSPA9, HK1, CYBB, LIPA, SLC40A1, GBA1 (32 draws) |

Passes 3 and 5 are the answers of the first paper. The files of these passes do not store the
name of the baseline, so `python -m cgread report` prints its default label for them. The table
above is the record.

## Reading rules

- Only a draw that the model ended itself counts. A draw that ran to the token limit is kept in
  the file and left out of every count.
- Listed up and listed down are counted separately. They are never added.
- A gene that is not on the gene list of the K562 decoder cannot be stored by any answer. *GBA1*
  is such a gene. It is left out of the test on the knocked-down gene.

## Files

```
score_knockdowns.py        the tables from the stored answers (numpy and scipy)
baseline_ranks.csv         rank of every knocked-down gene and every reference gene in the three
                           baselines, and whether the prompt shows it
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
