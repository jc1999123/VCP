"""构建 UniPert 可训练表（node_feats / 稀疏邻接 / gene2uniprot）。

输入（UniPert 项目数据）：
  data/ref_esm2_embs.pkl             {uniprot: [1280]}
  data/ref_target_seq.fasta          蛋白序列（节点顺序 = fasta 排序的 uniprot 集）
  data/ref_target_seq_similarity.csv 相似图边 (q, t, w)
  data/ref_targets.csv               gene -> uniprot
输出（table_dir）：
  node_feats.npy [N,1280] f32 | adj_indices.npy [2,E] int64 | adj_values.npy [E] f32
  node_names.json | gene2uniprot.json
"""
import json
import os
import pickle
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_adj(edge_index, edge_weight, num_nodes):
    rows = np.concatenate([edge_index[0], np.arange(num_nodes)])
    cols = np.concatenate([edge_index[1], np.arange(num_nodes)])
    wts = np.concatenate([edge_weight, np.ones(num_nodes, dtype=np.float32)])
    A = sp.coo_matrix((wts, (rows, cols)), shape=(num_nodes, num_nodes)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D = sp.diags(dinv)
    return (D @ A @ D).tocoo().astype(np.float32)


def main(src_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    data = os.path.join(src_dir, "data")

    with open(os.path.join(data, "ref_esm2_embs.pkl"), "rb") as f:
        esm2 = pickle.load(f)

    ids = []
    for line in open(os.path.join(data, "ref_target_seq.fasta")):
        if line.startswith(">"):
            h = line[1:].strip()
            ids.append(h.split("|")[1] if "|" in h else h)
    node_names = sorted(set(ids))
    node2id = {n: i for i, n in enumerate(node_names)}
    N = len(node_names)

    feats = np.stack([esm2[n] for n in node_names]).astype(np.float32)
    np.save(os.path.join(out_dir, "node_feats.npy"), feats)

    sim = pd.read_csv(os.path.join(data, "ref_target_seq_similarity.csv"), header=None)
    q = sim[0].map(node2id).to_numpy()
    t = sim[1].map(node2id).to_numpy()
    w = sim[2].to_numpy(dtype=np.float32)
    ok = ~(np.isnan(q) | np.isnan(t))
    q, t, w = q[ok].astype(np.int64), t[ok].astype(np.int64), w[ok]
    A = build_adj((t, q), w, N)
    np.save(os.path.join(out_dir, "adj_indices.npy"), np.stack([A.row, A.col]).astype(np.int64))
    np.save(os.path.join(out_dir, "adj_values.npy"), A.data.astype(np.float32))

    g2u = (
        pd.read_csv(os.path.join(data, "ref_targets.csv"))
        .dropna(subset=["Approved symbol", "UniProt accession"])
        .drop_duplicates()
    )
    mapping = {s: u for s, u in zip(g2u["Approved symbol"], g2u["UniProt accession"])}
    mapping.update({s.upper(): u for s, u in mapping.items()})
    json.dump(node_names, open(os.path.join(out_dir, "node_names.json"), "w"))
    json.dump(mapping, open(os.path.join(out_dir, "gene2uniprot.json"), "w"))
    print(f"nodes={N} edges={A.nnz} genes={len(mapping)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="UniPert root containing data/")
    parser.add_argument("output", help="Destination for derived tables")
    args = parser.parse_args()
    main(args.source, args.output)
