"""Load the published PC3 model with pre-encoded or raw perturbations."""
import hashlib
import json
from pathlib import Path

import torch

from .network import ForwardModel, VCP, VERSION
from .unipert_bank import UniPertBank


DEFAULT_CHECKPOINT = Path(__file__).with_name("weights") / "vcp_pc3_seed7.pt"
EXTERNAL_PREFIXES = ("fwd.bank.", "fwd.scgpt.")


def _encoder_digest(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        if key.startswith(EXTERNAL_PREFIXES):
            digest.update(key.encode())
            digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _mapping_digest(path):
    with Path(path).open(encoding="utf-8") as handle:
        values = json.load(handle)
    content = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_v27(checkpoint=None, device="cpu", *, scgpt=None, bank=None, bank_ckpt=None):
    """Return (model, config) for the selected checkpoint.

    The bundled weights accept an encoded perturbation (zp). To encode raw
    features, pass the scGPT directory, UniPert tables and UniPert checkpoint.
    Loading an original complete checkpoint also requires these three paths.
    """
    ck = torch.load(DEFAULT_CHECKPOINT if checkpoint is None else checkpoint,
                    map_location="cpu", weights_only=True)
    if ck.get("version") != VERSION or ck["args"].get("reverse_share_causal") is not True:
        raise ValueError("Expected final V27 shared-frozen PC3 weights")
    compact = ck.get("format") == "vcp-pc3-heads-v1"
    assets = (scgpt, bank, bank_ckpt)
    with_assets = all(path is not None for path in assets)
    if any(path is not None for path in assets) and not with_assets:
        raise ValueError("Provide scgpt, bank and bank_ckpt together")
    if not compact and not with_assets:
        raise ValueError("Loading a complete checkpoint requires scgpt, bank and bank_ckpt")
    a = {key: val for key, val in ck["args"].items()
         if key not in {"bank", "bank_ckpt", "scgpt", "pca_path"}}
    if with_assets:
        for path in assets:
            if not Path(path).exists():
                raise FileNotFoundError(path)
        if compact:
            for root, name in ((scgpt, "vocab.json"), (bank, "gene2uniprot.json"),
                               (bank, "node_names.json")):
                if _mapping_digest(Path(root) / name) != ck["mapping_hashes"][name]:
                    raise ValueError(f"External mapping differs from the PC3 study: {name}")
    state = ck["state"]
    # The study initialized UniPert before scGPT. The upstream scGPT checkpoint
    # leaves several transformer tensors at this seed's initialization.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(a["seed"])
        encoder_bank = UniPertBank(bank, ckpt_path=bank_ckpt) if with_assets else None
        forward = ForwardModel(
            scgpt, encoder_bank, x_dim=state["fwd.dec_lin.weight"].shape[0], dz=a["dz"],
            cell_dim=state["fwd.cell_proj.0.weight"].shape[1], freeze_scgpt=True,
            n_subsets=state["fwd.res_gate"].numel(), n_pid=state["fwd.pid_emb.weight"].shape[0] - 1,
            ode_time_scale=a["ode_time_scale"], ode_gate_init=a["ode_gate_init"],
            ode_max_step=a["ode_max_step"], ode_max_steps=a["ode_max_steps"],
        )
        model = VCP(forward, reverse_init_std=a["reverse_init_std"])
    if compact and with_assets:
        external = {k: v for k, v in model.state_dict().items() if k.startswith(EXTERNAL_PREFIXES)}
        if _encoder_digest(external) != ck["encoder_sha256"]:
            raise ValueError("External encoder tensors differ from the frozen PC3 study encoders")
        state = {**external, **state}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), a
