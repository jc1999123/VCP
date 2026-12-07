# Virtual Cell Pairs (VCP)

VCP predicts the treated expression profile of a PC3 cell population from its assigned control and estimates the control profile from a treated population. This repository includes the final 949-gene PC3 model (V27), its trained weights and three selected downstream tasks.


| Task | Evaluation set | Result |
| --- | --- | --- |
| [PC3 held-out drugs](downstream/pc3/README.md) | 32 drugs at 6 and 24 h, 64 profiles | Treated-profile MSE 0.082608, control-recovery MSE 0.005545 |
| [PC3 held-out genetic targets](downstream/pc3/README.md) | 24 shRNA targets at 96 and 144 h, 48 profiles | Treated-profile MSE 0.132451, control-recovery MSE 0.016629 |
| [U2OS stress responses](downstream/u2os/README.md) | 29 conditions across a dose series, a time course and an ATF4 knockout experiment | Mean Pearson correlation 0.8953, 0.8960 and 0.7910, respectively |

The two PC3 tasks use all records for the selected held-out groups. Their recovery targets are four shared, time-matched control means. The U2OS estimator fits one observed replicate per condition and predicts the remaining replicates independently of the PC3 model.

## Run the examples

Use Python 3.10 or 3.11. Run the following commands from the repository root. The weights and evaluation inputs are included. Both examples run on GPU.

```sh
python -m pip install -r requirements.txt
python -m downstream.pc3.evaluate --out results/pc3.csv
python -m downstream.u2os.evaluate --out results/u2os.csv
```

To repeat the final recovery training stage with the published frozen forward model, run the commands below. The training recipe, input coordinates and optional upstream encoders are documented in the [model guide](model/README.md).

```sh
python -m model.train --out results/retrained.pt
python -m downstream.pc3.evaluate --checkpoint results/retrained.pt
```
