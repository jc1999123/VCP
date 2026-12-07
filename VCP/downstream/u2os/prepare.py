"""Build the replicate-level U2OS inputs from the two GEO supplementary TPM tables."""
import argparse
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np


def read_tpm(path, genes):
    open_table = gzip.open if path.suffix == ".gz" else open
    with open_table(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows)
        samples = header[2:]
        symbol_index = header.index("gene_name")
        symbols, values = [], []
        for row in rows:
            symbols.append(row[symbol_index].upper())
            values.append(np.asarray(row[2:], dtype=np.float32))
    expression = np.stack(values)
    if np.nanpercentile(expression, 99) > 60:
        expression = np.log1p(expression)
    expression = np.nan_to_num(expression)
    gene_index = {gene: i for i, gene in enumerate(genes)}
    aligned = np.zeros((len(samples), len(genes)), dtype=np.float32)
    measured = np.zeros(len(genes), dtype=bool)
    for source, symbol in enumerate(symbols):
        if symbol in gene_index:
            target = gene_index[symbol]
            aligned[:, target] = expression[source]
            measured[target] = True
    return samples, aligned, measured


def records(panel, names):
    fixed_dose = float(np.log10(0.195) - 9.0)
    for index, name in enumerate(names):
        if panel == "ap20187_dose":
            match = re.match(r"DmrPERK_Dim([\d.]+)_(\d+)h_rep\d", name)
            if match:
                dose, time = map(float, match.groups())
                yield index, "DmrPERK_UT_0h", time, np.log10(max(dose, 1e-3)) - 9.0
        elif panel == "ap20187_time":
            match = re.match(r"WT_DmrPERK_Dim_(\d+)h_rep\d", name)
            if match:
                yield index, "WT_DmrPERK_NT_0h", int(match[1]), fixed_dose
        else:
            match = re.match(r"ATF4KO_DmrPERK_(NT|Dim)_(\d+)h_rep\d", name)
            if match:
                time = int(match[2])
                yield index, f"WT_DmrPERK_{match[1]}_{time}h", time, fixed_dose if time else 0.0


def add_panel(data, panel, table):
    names, expression, measured = table
    rows = list(records(panel, names))
    if not rows:
        raise ValueError(f"No matching samples for {panel}.")
    deltas, times, doses, samples = [], [], [], []
    for index, prefix, time, dose in rows:
        controls = [i for i, name in enumerate(names) if name.startswith(prefix + "_rep")]
        if not controls:
            raise ValueError(f"No controls for {names[index]}.")
        deltas.append(expression[index] - expression[controls].mean(axis=0))
        times.append(time)
        doses.append(dose)
        samples.append(names[index])
    knockout = panel == "atf4_knockout"
    arrays = dict(
        delta=np.asarray(deltas, dtype=np.float16),
        mask=np.broadcast_to(measured, (len(rows), len(measured))),
        cell=np.repeat("U2OS:ATF4KO" if knockout else "U2OS:DmrPERK", len(rows)),
        perturbation=np.repeat("ATF4" if knockout else "AP20187", len(rows)),
        hours=np.asarray(times, dtype=np.float32),
        log_dose=np.asarray(doses, dtype=np.float32),
        samples=np.asarray(samples),
    )
    data.update({f"{panel}_{key}": val for key, val in arrays.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dose-tpm", type=Path, required=True, help="GSE273601 TPM table")
    parser.add_argument("--time-tpm", type=Path, required=True, help="GSE273599 TPM table")
    parser.add_argument("--gene-order", type=Path, help="Optional JSON list of model gene symbols")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.gene_order:
        genes = np.asarray(json.loads(args.gene_order.read_text(encoding="utf-8")))
    else:
        with np.load(Path(__file__).with_name("panels.npz"), allow_pickle=False) as published:
            genes = published["genes"]
    data = {"genes": genes}
    add_panel(data, "ap20187_dose", read_tpm(args.dose_tpm, genes))
    time_table = read_tpm(args.time_tpm, genes)
    for panel in ("ap20187_time", "atf4_knockout"):
        add_panel(data, panel, time_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)


if __name__ == "__main__":
    main()
