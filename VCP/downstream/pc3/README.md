# Held-out perturbations in PC3 cells

Evaluate the final shared-CDP checkpoint (seed 7) on two complete test groups from the study's fixed PC3 split. Each drug occurs at 6 and 24 hours. Each shRNA target occurs at 96 and 144 hours. All records for these drugs and targets were held out of PC3 training. The controls are time-matched group means, with four distinct reference profiles across the two tasks. Each expression profile has 949 ordered gene coordinates.

Run from the repository root after installing the dependencies.

```sh
python -m downstream.pc3.evaluate
python -m downstream.pc3.evaluate --task gene_target_holdout --out results/pc3_targets.csv
```

To evaluate recovery weights trained with the same frozen perturbation encoder, supply the compact checkpoint with `--checkpoint results/retrained.pt`.

| Study test group | Groups | Records | Forward MSE | Recovery MSE | Cycle MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out drugs | 32 | 64 | 0.082608 | 0.005545 | 0.082545 |
| Held-out genetic targets | 24 | 48 | 0.132451 | 0.016629 | 0.105726 |

Forward prediction starts from the assigned control and estimates the treated profile. Recovery starts from the observed treated profile and estimates its assigned control. Cycle reconstruction feeds that recovered control back into the frozen forward model and scores the reconstructed treated profile. Each metric averages squared error over the measured genes of a record, then gives equal weight to each record. Lower values indicate closer agreement in rank-normalized expression.

## Evaluation data

The included `test_inputs.npz` contains all 112 selected test records from the study's PC3 benchmark. Chemical profiles come from the LINCS PC3 drug time series. Genetic profiles come from the LINCS Level 3 shRNA experiment. The `source_row` indices refer to the study-prepared `lincs_v1.npz` and `pert_gene_time.npz`, respectively. [LINCS L1000 study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742)

| Array | Meaning |
| --- | --- |
| `genes` | Symbols in checkpoint column order. |
| `control`, `treated`, `mask` | One assigned control, measured treated profile and observed-gene mask per record. Each profile was transformed independently by ranking the observed genes and taking the standard normal quantile at (zero-based rank + 0.5) / number of observed genes. |
| `zp` | Frozen 64-component perturbation embedding per record. The original checkpoint encoded these from the perturbation features below, independently of the treated expression. The evaluation reads these embeddings and performs the forward and reverse computations with the bundled weights. |
| `u_cp`, `tgt_idx`, `tgt_mask`, `gene_idx`, `gene_mask` | Original 2,048-component chemical fingerprint, drug target node indices and their mask, and shRNA target node indices and their mask. Unused indices are padded with -1. |
| `ptype`, `ld`, `pid`, `t`, `ds_id` | Perturbation type (0 for drug, 1 for genetic), archived log-dose input (0 here), held-out identity code (-1), exposure in hours and dataset index (0 for chemical, 1 for genetic). |
| `task`, `perturbation`, `group` | Evaluation task name, original perturbation identifier and held-out group (compound ID or target gene symbol). |
| `subset_row`, `source_row` | Zero-based rows in the PC3 subset and its study-prepared source file. |

The reference scores above come from the study run's `per_seed_metrics.csv` for `v27_shared_frozen`, seed 7. The original complete checkpoint has SHA-256 `8c8044bd2ecf38b5bdd8808277c6f200ff314492e5ed27b62c81e263416be66f`. The original split used seed 20261024. Its manifest has SHA-256 `43f8b90d98405e627669f54d076e25ac9ba095b6e906a65326b72b86f4009950`.
