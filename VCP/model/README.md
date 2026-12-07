# Final PC3 model

The published model pairs a fixed forward map with a learned recovery map that shares the forward map's causal module. Both operate on 949 genes in within-profile rank-normal coordinates. The intervention is a 64-component vector. Time is expressed in hours. Chemical records have domain ID 0 and genetic records have domain ID 1.

## Use a trained checkpoint

This example predicts both directions for a real study record. Run it from the repository root.

```python
import numpy as np
import torch
from model import load_v27

model, _ = load_v27()
with np.load("downstream/pc3/test_inputs.npz", allow_pickle=False) as data:
    x, y, mask, zp, hours, domain = (
        torch.from_numpy(data[key][:1])
        for key in ("control", "treated", "mask", "zp", "t", "ds_id")
    )
with torch.inference_mode():
    treated = model.forward_expression(x, mask, zp, hours, domain)
    control = model.reverse_expression(y, mask, zp, hours, domain)
```

The bundled checkpoint contains the 137 VCP-specific state tensors from the final shared-CDP seed-7 run. The frozen upstream encoders' outputs for the study inputs are included with the examples. Preserving their 32-bit values makes the two expression maps usable without an encoder download. The full source checkpoint had SHA-256 `8c8044bd2ecf38b5bdd8808277c6f200ff314492e5ed27b62c81e263416be66f`.

## Refit the recovery map

```sh
python -m model.train --out results/retrained.pt
python -m downstream.pc3.evaluate --checkpoint results/retrained.pt
```

The refit starts from the published frozen forward map and initializes a fresh recovery map with the study seed. The loop runs 600 AdamW updates, alternates chemical and genetic batches, and validates at updates 200, 400 and 600. Per-task validation combines control recovery and treated-profile cycle errors, normalized by the frozen baseline's validation errors. All three original validation groups enter model selection, including the 120 h group. The two released test groups are evaluated separately after fitting. Use `--device cpu` to select CPU training explicitly.

`pc3_training.npz` contains 128 paired and 128 treated-only training records per domain, two control profiles per domain and the original validation rows. Expression, masks and the frozen perturbation embeddings preserve the study gene order. The paired rows include assigned controls. The treated-only rows include the treated endpoint. Stratum, condition, eligible time interval and training membership fields reproduce the original augmentation rules. The `row` indices identify the original prepared assay rows for comparing the split to the [held-out inputs](../downstream/pc3/README.md). The data derive from the LINCS PC3 chemical and shRNA profiles. [GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742)

## Encode new perturbations

For raw feature encoding, obtain the whole-human scGPT checkpoint (matching `args.json`, `vocab.json` and `best_model.pt`) and the UniPert checkpoint plus its four reference data files. The separately sourced encoders must match the study versions. The loader checks their frozen tensors and mapping tables. [scGPT model zoo](https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo) · [UniPert](https://github.com/lynn-1998/UniPert)

```sh
python -m pip install pandas scipy tqdm
python -m model.build_unipert_tables path/to/UniPert assets/unipert_tables
```

```python
from model import load_v27

model, _ = load_v27(
    scgpt="assets/scGPT-human",
    bank="assets/unipert_tables",
    bank_ckpt="path/to/UniPert/current_model/unipert_model.pt",
)
```

Call `model.encode_perturbation(batch)` with the fingerprints, molecular indices, masks, dose and perturbation type in the [PC3 input schema](../downstream/pc3/README.md). Use the resulting `zp` with the expression maps above. The scGPT implementation retains its [upstream MIT license](vendor/scgpt/LICENSE).
