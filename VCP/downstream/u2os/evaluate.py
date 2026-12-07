"""Reproduce the U2OS within-experiment replicate prediction in Figure 4c."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PANELS = ("ap20187_dose", "ap20187_time", "atf4_knockout")
HERE = Path(__file__).resolve().parent


def pearson(predicted, observed):
    a = predicted.astype(np.float64)
    b = observed.astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / norm) if norm > 0 else 0.0


def evaluate(delta, mask, cell, perturbation, hours, log_dose):
    """Fit each panel from the first observed replicate of each condition."""
    keys = np.array([
        f"{c}|{p}|{t:.1f}|{d:.2f}" for c, p, t, d in zip(cell, perturbation, hours, log_dose)
    ])
    groups = [np.flatnonzero(keys == key) for key in np.unique(keys)]
    groups = [rows for rows in groups if len(rows) >= 2]
    if not groups:
        raise ValueError("At least one condition must have multiple replicates.")
    adapt = [rows[0] for rows in groups]
    time = np.log1p(np.maximum(hours, 0))
    dose = log_dose - log_dose.mean()
    design = np.stack([np.ones_like(time), time, dose, time**2, dose**2, time * dose], axis=1)
    features = design[adapt]
    valid = mask[adapt]
    responses = delta[adapt]
    # The study used one shared Gram matrix. Missing gene responses contribute zero to the RHS.
    normal = features.T @ features + 0.1 * np.eye(features.shape[1])
    weights = np.linalg.solve(normal, features.T @ np.where(valid, responses, 0)).astype(np.float32)
    weights[:, valid.sum(axis=0) < 2] = 0
    smooth = design @ weights

    copy_scores, blend_scores = [], []
    for ref, *test in groups:
        measured = mask[test].all(axis=0)
        if measured.sum() < 3:
            continue
        truth = delta[test].mean(axis=0)[measured]
        first = delta[ref]
        blend = (0.5 * first + 0.5 * smooth[test]).mean(axis=0)
        copy_scores.append(pearson(first[measured], truth))
        blend_scores.append(pearson(blend[measured], truth))
    if not copy_scores:
        raise ValueError("Each test condition has fewer than three jointly measured genes.")
    return len(copy_scores), np.mean(copy_scores), np.mean(blend_scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "panels.npz")
    parser.add_argument("--out", type=Path, help="Write panel-level scores to a CSV file.")
    args = parser.parse_args()
    results = [["panel", "n_conditions", "copy_replicate_pcc", "equal_blend_pcc"]]
    with np.load(args.inputs, allow_pickle=False) as panels:
        for panel in PANELS:
            fields = ("delta", "mask", "cell", "perturbation", "hours", "log_dose")
            delta, mask, *metadata = [panels[f"{panel}_{field}"] for field in fields]
            results.append([panel, *evaluate(delta.astype(np.float32), mask, *metadata)])
    csv.writer(sys.stdout, lineterminator="\n").writerows(results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(results)


if __name__ == "__main__":
    main()
