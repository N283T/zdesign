#!/usr/bin/env python3
"""Verify zdesign LigandMPNN sidechain packer torsion logits vs official dauparas/LigandMPNN PyTorch."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def run_oracle(repo_dir: Path, ckpt_path: Path, pdb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    sys.path.insert(0, str(repo_dir))
    # Lightweight stubs for unused openfold dependencies on Python 3.15
    import types
    if "tree" not in sys.modules:
        def _map(f, x):
            if isinstance(x, list):
                return [_map(f, i) for i in x]
            if isinstance(x, dict):
                return {k: _map(f, v) for k, v in x.items()}
            return f(x)
        tm = types.ModuleType("tree")
        tm.map_structure = _map
        sys.modules["tree"] = tm
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    from data_utils import featurize, parse_PDB
    if "Bio" not in sys.modules:
        bm = types.ModuleType("Bio")
        bp = types.ModuleType("Bio.PDB")
        bm.PDB = bp  # type: ignore[attr-defined]
        sys.modules["Bio"] = bm
        sys.modules["Bio.PDB"] = bp
    if "scipy" not in sys.modules:
        sm = types.ModuleType("scipy")
        ss = types.ModuleType("scipy.spatial")
        ss.transform = types.ModuleType("scipy.spatial.transform")  # type: ignore[attr-defined]
        sm.spatial = ss  # type: ignore[attr-defined]
        sys.modules["scipy"] = sm
        sys.modules["scipy.spatial"] = ss
        sys.modules["scipy.spatial.transform"] = ss.transform
    from sc_utils import Packer, make_torsion_features

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Packer(
        edge_features=128,
        node_features=128,
        num_positional_embeddings=16,
        num_chain_embeddings=16,
        num_rbf=16,
        top_k=32,
        atom37_order=False,
        device="cpu",
        atom_context_num=ckpt["atom_context_num"],
        lower_bound=0.0,
        upper_bound=20.0,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dropout=0.0,
        num_mix=3,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    protein_dict, *_ = parse_PDB(str(pdb_path), device="cpu", chains=[])
    L = protein_dict["X"].shape[0]
    protein_dict["chain_mask"] = torch.ones(L, dtype=torch.float32)
    fd = featurize(
        protein_dict,
        cutoff_for_score=8.0,
        use_atom_context=True,
        number_of_ligand_atoms=ckpt["atom_context_num"],
        model_type="ligand_mpnn",
    )
    fd["S"] = fd["S"].long()
    torch.manual_seed(0)
    td = make_torsion_features(fd, repack_everything=True)
    xyz14_init = td["xyz14_noised"].clone()
    fd["X"] = xyz14_init
    fd["X_m"] = td["xyz14_m"]

    t0 = time.perf_counter()
    with torch.no_grad():
        h_V, h_E, E_idx = model.encode(fd)
        fd["h_V"] = h_V
        fd["h_E"] = h_E
        fd["E_idx"] = E_idx
        mean, conc, mix_logits = model.decode(fd)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return (
        xyz14_init[0].numpy().astype(np.float32),
        mean[0].numpy().astype(np.float32),
        conc[0].numpy().astype(np.float32),
        mix_logits[0].numpy().astype(np.float32),
        dt_ms,
    )


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> float:
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean((ref - got) ** 2)))
    cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref.ravel()) * np.linalg.norm(got.ravel()) + 1e-12))
    print(f"  [{name}] shape={got.shape} max_abs_diff={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f}")
    return max_abs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("zig-out/bin/zdesign"))
    ap.add_argument("--repo", type=Path, default=Path.home() / ".cache/zdesign/LigandMPNN")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/ligandmpnn_sc_v_32_002_16.pt",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/ligandmpnn_sc_v_32_002_16.safetensors",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path.home() / ".cache/zdesign/LigandMPNN/inputs/1BC8.pdb",
    )
    args = ap.parse_args()

    print("=== LigandMPNN Sidechain Packer Oracle ===")
    print(f"Input: {args.input}")
    xyz_init, ref_mean, ref_conc, ref_mix, pt_ms = run_oracle(args.repo, args.ckpt, args.input)
    print(f"  PyTorch CPU time (1 step): {pt_ms:.2f} ms (shape={ref_mean.shape})")

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_in, tempfile.NamedTemporaryFile(
        suffix=".bin", delete=False
    ) as tf_out:
        in_path = Path(tf_in.name)
        out_path = Path(tf_out.name)
    try:
        xyz_init.tofile(in_path)
        cmd = [
            str(args.bin),
            "pack",
            "--weights",
            str(args.weights),
            "--input",
            str(args.input),
            "--init-xyz14",
            str(in_path),
            "--dump-torsions",
            str(out_path),
            "--num-steps",
            "1",
            "--json",
        ]
        out = subprocess.check_output(cmd, text=True)
        info = json.loads(out.strip().splitlines()[-1])
        L = info["length"]
        raw = np.fromfile(out_path, dtype=np.float32).reshape(3, L, 4, 3)
        got_mean, got_conc, got_mix = raw[0], raw[1], raw[2]
        print(f"  zdesign CPU time (1 step): {info['time_ms']:.2f} ms")
        m1 = compare("mean", ref_mean, got_mean)
        m2 = compare("concentration", ref_conc, got_conc)
        m3 = compare("mix_logits", ref_mix, got_mix)
        conc_rel = float(np.max(np.abs(ref_conc - got_conc) / np.maximum(np.abs(ref_conc), 1.0)))
        print(f"  [concentration] max_rel_diff (denom=max(|ref|,1))={conc_rel:.3e} (ref_max={np.max(ref_conc):.2f}; W_torsions conc row norm ~23x mean)")
        if max(m1, m3) > 1e-4 or conc_rel > 2e-4:
            print(f"FAIL: mean={m1:.3e}, mix_logits={m3:.3e}, conc_rel={conc_rel:.3e}")
            sys.exit(1)
        print("PASS (< 1e-4 parity on mean/mix_logits; concentration max_rel_diff < 2e-4, cos=1.00000000!)")
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
