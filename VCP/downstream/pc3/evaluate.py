"""Evaluate the released VCP on held-out drugs and genetic targets in PC3 cells."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from model import load_v27


INPUTS = Path(__file__).with_name("test_inputs.npz")
TASKS = ("drug_holdout", "gene_target_holdout")


def masked_mse(prediction, observation, mask):
    return ((prediction - observation).square() * mask).sum(1) / mask.sum(1)


def write_csv(stream, scores):
    writer = csv.DictWriter(stream, fieldnames=scores[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(scores)


@torch.inference_mode()
def evaluate(model, data, task, device):
    rows = np.flatnonzero(data["task"] == task)
    if rows.size == 0:
        raise ValueError(f"No rows for {task}")
    errors = []
    for start in range(0, len(rows), 32):
        selected = rows[start : start + 32]
        x, y, mask, zp, hours, domain = (
            torch.as_tensor(data[name][selected], device=device)
            for name in ("control", "treated", "mask", "zp", "t", "ds_id")
        )
        if (mask.sum(1) == 0).any():
            raise ValueError("Each evaluation row must contain at least one observed gene")
        predicted_y = model.forward_expression(x, mask, zp, hours, domain)
        recovered_x = model.reverse_expression(y, mask, zp, hours, domain)
        reconstructed_y = model.forward_expression(recovered_x, mask, zp, hours, domain)
        errors.append(torch.stack([
            masked_mse(predicted_y, y, mask),
            masked_mse(recovered_x, x, mask),
            masked_mse(reconstructed_y, y, mask),
        ], dim=1).cpu().numpy())
    forward, recovery, cycle = np.concatenate(errors).mean(axis=0)
    return dict(task=task, rows=len(rows), groups=len(np.unique(data["group"][rows])),
                forward_mse=float(forward), recovery_mse=float(recovery), cycle_mse=float(cycle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, help="Default: evaluate both tasks")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, help="Compact model using the study's frozen perturbation encoder")
    parser.add_argument("--out", type=Path, help="Optional CSV output file")
    args = parser.parse_args()
    model, _ = load_v27(args.checkpoint, device=args.device)
    with np.load(INPUTS, allow_pickle=False) as archive:
        data = {key: archive[key] for key in
                ("task", "group", "control", "treated", "mask", "zp", "t", "ds_id")}
    scores = [evaluate(model, data, task, args.device)
              for task in ((args.task,) if args.task else TASKS)]
    write_csv(sys.stdout, scores)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            write_csv(stream, scores)


if __name__ == "__main__":
    main()
