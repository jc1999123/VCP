# U2OS stress-response prediction

Figure 4c estimates the expression change in held-out U2OS replicates after seeing one treated replicate per condition. This within-experiment estimator uses NumPy on CPU. It runs independently of the V27 checkpoint.

Run from the repository root. The included `panels.npz` contains replicate-level expression changes, masks, gene symbols, sample names and condition metadata for all three analyses.

```sh
python downstream/u2os/evaluate.py --out results/u2os.csv
```

| Panel | Conditions | Copy first replicate, PCC | Equal blend, PCC |
| --- | ---: | ---: | ---: |
| AP20187 dose × time | 18 | 0.8808 | 0.8953 |
| AP20187 time course | 5 | 0.8781 | 0.8960 |
| ATF4 knockout | 6 | 0.7722 | 0.7910 |

Each condition has three replicates. The analysis groups rows by cell line, perturbation, time (one decimal place) and encoded dose (two decimal places). It uses the first sample in file order from each group to fit a ridge regression across conditions. The features are an intercept, log(1 + time), centered log-dose, their squares and their product. The ridge penalty is 0.1. The estimate averages the ridge prediction and the first replicate with equal weights. The two remaining replicates supply the mean observed response for scoring. Pearson correlation is computed across genes present in both held-out replicates and then averaged equally across conditions.

## Rebuild the inputs

Download `GSE273601_DmrPERK_Dose_Response_TPMs.txt.gz` and `GSE273599_WT_ATF4KO_TPMs.txt.gz` from the supplementary files on the respective GEO records. [Dose response, GSE273601](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273601) · [Time course and knockout, GSE273599](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273599)

```sh
python downstream/u2os/prepare.py --dose-tpm GSE273601_DmrPERK_Dose_Response_TPMs.txt.gz --time-tpm GSE273599_WT_ATF4KO_TPMs.txt.gz --out results/u2os_inputs.npz
python downstream/u2os/evaluate.py --inputs results/u2os_inputs.npz
```

The builder restores the study's 8,434-gene order from the included archive, with 8,424 genes mapped in each source. Treated samples are compared with the untreated mean for the two chemical panels. Knockout samples use wild-type controls at the matching time and treatment. The preparation preserves the historical numeric parsing of the dose-series column codes (`Dim01` → 1, `Dim195` → 195, `Dim3` → 3 before the log conversion). These codes are needed to reproduce the ridge features. The replicate matrices and all six mean PCC values were checked against the archived study outputs.
