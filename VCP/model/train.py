"""Refit the final PC3 recovery model from its frozen forward weights."""
import argparse
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import VCP, load_v27
from .checkpoint import DEFAULT_CHECKPOINT


TRAINING_INPUTS = Path(__file__).with_name("pc3_training.npz")
DOMAINS = ("chemical", "genetic")
VALIDATION_TASKS = ("drug_holdout", "gene_target_holdout", "gene_time_120h")
SEED = 7
STEPS = 600


def read_tables(path, device):
    tables = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in archive.files:
            if "/" not in name:
                continue
            table, field = name.rsplit("/", 1)
            if field != "row":
                tables.setdefault(table, {})[field] = torch.from_numpy(archive[name]).to(device)
    return tables


@torch.no_grad()
def validation_score(model, tables):
    model.eval()
    scores = []
    for task in VALIDATION_TASKS:
        table = tables["validation/" + task]
        x, y, mask = (table[k] for k in ("Xrn", "Y_cf", "mask"))
        args = (mask, table["zp"], table["t"], table["ds_id"])
        recovered = model.reverse_expression(y, *args)
        cycled = model.forward_expression(recovered, *args)
        reverse_mse = (((recovered - x).square() * mask).sum(1) / mask.sum(1)).mean().item()
        cycle_mse = (((cycled - y).square() * mask).sum(1) / mask.sum(1)).mean().item()
        base_reverse, base_cycle = table["baseline"].tolist()
        scores.append(reverse_mse / base_reverse + 0.2 * cycle_mse / base_cycle)
    return float(np.mean(scores))


def fit(tables, device):
    published, _ = load_v27()
    torch.manual_seed(27000 + SEED)
    model = VCP(published.fwd).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    rng = np.random.default_rng(1000 + SEED)
    best_score, best_state, best_step = math.inf, None, 0
    for step in range(STEPS):
        domain = DOMAINS[step % 2]
        if step % 10 in (0, 1):
            block = "B"  # independent controls
        elif step % 3 == 0:
            block = "T"  # treated expression only
        else:
            block = "A"  # paired rows
        table = tables[f"{domain}/{block}"]
        size = len(table["t"])
        indices = torch.as_tensor(rng.choice(size, min(size, 24), replace=False), device=device)
        batch = {k: v[indices] for k, v in table.items()}
        batch.update(observation=block, cf_treated_only=(block == "T"),
                     cf_enhancement={"anchor_weight": 0.1, "time_weight": 0.1})
        torch.manual_seed(SEED * 100000 + step)
        model.train()
        optimizer.param_groups[0]["lr"] = 2e-4 * (0.1 + 0.45 * (1 + math.cos(math.pi * step / STEPS)))
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch)["total"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at update {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            score = validation_score(model, tables)
            print(f"Update {step + 1}/{STEPS}  validation score {score:.8f}", flush=True)
            if score < best_score:
                best_score, best_step = score, step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training finished without a finite validation score")
    return best_state, best_step, best_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("results/retrained.pt"))
    args = parser.parse_args()
    if args.out.resolve() == DEFAULT_CHECKPOINT.resolve():
        parser.error("Choose a separate output path for the refit.")
    torch.set_num_threads(3)
    state, best_step, score = fit(read_tables(TRAINING_INPUTS, args.device), args.device)
    # Retain the upstream encoder fingerprints so the refit also accepts raw features.
    artifact = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
    artifact.update(state=state, refit={"selected_step": best_step, "validation_score": score})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(artifact, temp)
        os.replace(temp, args.out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved update {best_step} to {args.out}")


if __name__ == "__main__":
    main()
