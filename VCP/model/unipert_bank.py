"""UniPert ECFP4 and protein-graph encoders for raw perturbation features."""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class UniPertBank(nn.Module):
    def __init__(self, table_dir, ckpt_path=None, ecfp_dim=2048, esm_dim=1280, emb_dim=256):
        super().__init__()
        self.emb_dim = emb_dim
        self.ecfp_dim = ecfp_dim

        with open(os.path.join(table_dir, "node_names.json"), encoding="utf-8") as handle:
            node_names = json.load(handle)
        self.register_buffer(
            "node_feats",
            torch.from_numpy(np.load(os.path.join(table_dir, "node_feats.npy"))).float(),
        )
        idx = np.load(os.path.join(table_dir, "adj_indices.npy"))
        val = np.load(os.path.join(table_dir, "adj_values.npy"))
        self.register_buffer("adj_indices", torch.from_numpy(idx).long())
        self.register_buffer("adj_values", torch.from_numpy(val).float())
        self.n_nodes = len(node_names)
        self.node2id = {n: i for i, n in enumerate(node_names)}
        with open(os.path.join(table_dir, "gene2uniprot.json"), encoding="utf-8") as handle:
            self.gene2uniprot = json.load(handle)

        self.cp_linear = nn.Linear(ecfp_dim, emb_dim)
        self.gcn1 = nn.Linear(esm_dim, emb_dim)
        self.gcn2 = nn.Linear(emb_dim, emb_dim)
        self.bn1 = nn.BatchNorm1d(emb_dim, momentum=0.99)
        self.bn2 = nn.BatchNorm1d(emb_dim, momentum=0.99)
        self.prelu1 = nn.PReLU(1)
        self.prelu2 = nn.PReLU(1)
        self.null_gene = nn.Parameter(torch.zeros(emb_dim))
        self.null_pert = nn.Parameter(torch.zeros(emb_dim))

        if ckpt_path and os.path.exists(ckpt_path):
            self._load_ckpt(ckpt_path)

    def _load_ckpt(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            self.cp_linear.weight.copy_(ckpt["cp_encoder"]["linear_layer.weight"])
            self.cp_linear.bias.copy_(ckpt["cp_encoder"]["linear_layer.bias"])
            t = ckpt["tgt_encoder"]
            self.gcn1.weight.copy_(t["model.module_0.lin.weight"])
            self.gcn1.bias.copy_(t["model.module_0.bias"])
            self.gcn2.weight.copy_(t["model.module_3.lin.weight"])
            self.gcn2.bias.copy_(t["model.module_3.bias"])
            self.bn1.weight.copy_(t["model.module_1.module.weight"])
            self.bn1.bias.copy_(t["model.module_1.module.bias"])
            self.bn1.running_mean.copy_(t["model.module_1.module.running_mean"])
            self.bn1.running_var.copy_(t["model.module_1.module.running_var"])
            self.bn2.weight.copy_(t["model.module_4.module.weight"])
            self.bn2.bias.copy_(t["model.module_4.module.bias"])
            self.bn2.running_mean.copy_(t["model.module_4.module.running_mean"])
            self.bn2.running_var.copy_(t["model.module_4.module.running_var"])
            self.prelu1.weight.copy_(t["model.module_2.weight"])
            self.prelu2.weight.copy_(t["model.module_5.weight"])

    def node_reps(self):
        """GCN 前向：[N, 1280] -> [N, 256]（可训练；fp32，autocast 关闭以支持稀疏乘）。"""
        with torch.autocast("cuda", enabled=False):
            A = torch.sparse_coo_tensor(
                self.adj_indices, self.adj_values.float(), (self.n_nodes, self.n_nodes)
            )
            x = self.gcn1(self.node_feats.float())
            x = torch.sparse.mm(A, x)
            x = self.prelu1(self.bn1(x))
            x = self.gcn2(x)
            x = torch.sparse.mm(A, x)
            x = self.prelu2(self.bn2(x))
        return x

    def gene_index(self, symbols):
        """gene symbol -> node id（缺省返回 -1）。"""
        out = []
        for g in symbols:
            uid = self.gene2uniprot.get(g) or self.gene2uniprot.get(g.upper())
            out.append(self.node2id.get(uid, -1) if uid else -1)
        return np.asarray(out, dtype=np.int64)

    def encode_drug(self, ecfp, tgt_idx, tgt_mask, node_reps=None):
        """ecfp [B,2048]; tgt_idx [B,T] long(-1=pad); tgt_mask [B,T]"""
        u_cp = self.cp_linear(ecfp)
        if node_reps is None:
            node_reps = self.node_reps()
        has_t = tgt_mask.sum(1, keepdim=True) > 0
        safe = tgt_idx.clamp(min=0)
        gather = node_reps[safe] * tgt_mask[:, :, None]  # [B,T,256]
        u_tgt = gather.sum(1) / tgt_mask.sum(1, keepdim=True).clamp(min=1.0)
        u_tgt = torch.where(has_t, u_tgt, self.null_pert[None, :].expand_as(u_tgt))
        return u_cp, u_tgt

    def encode_gene(self, node_idx, node_mask, node_reps=None):
        """node_idx [B,Tg] long（-1 = pad）；node_mask [B,Tg] float。平均后返回 [B,256]。"""
        if node_reps is None:
            node_reps = self.node_reps()
        has = node_mask.sum(1) > 0
        safe = node_idx.clamp(min=0)
        u = (node_reps[safe] * node_mask[:, :, None]).sum(1) / node_mask.sum(1, keepdim=True).clamp(
            min=1.0
        )
        return torch.where(has[:, None], u, self.null_gene[None, :].expand_as(u))

    def ecfp_from_smiles(self, smiles_list, cache=None):
        from rdkit import Chem
        from rdkit.Chem import AllChem

        out = np.zeros((len(smiles_list), self.ecfp_dim), np.float32)
        if cache is None:
            cache = {}
        for i, sm in enumerate(smiles_list):
            v = cache.get(sm)
            if v is None:
                mol = Chem.MolFromSmiles(sm) if sm else None
                if mol is None:
                    v = np.zeros(self.ecfp_dim, np.float32)
                else:
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=self.ecfp_dim)
                    v = np.array(fp, dtype=np.float32)
                cache[sm] = v
            out[i] = v
        return out
