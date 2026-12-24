#!/usr/bin/env python3
"""Verify zdesign LigandMPNN log_probs parity vs official dauparas/LigandMPNN PyTorch."""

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


def run_oracle(
    repo_dir: Path,
    ckpt_path: Path,
    pdb_path: Path,
    backbone_only: bool,
    use_atom_context: bool = True,
) -> tuple[np.ndarray, float, int]:
    sys.path.insert(0, str(repo_dir))
    from data_utils import featurize, parse_PDB
    from model_utils import ProteinMPNN

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=ckpt["num_edges"],
        device="cpu",
        atom_context_num=ckpt["atom_context_num"],
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    protein_dict, *_ = parse_PDB(str(pdb_path), device="cpu", chains=[])
    L = protein_dict["X"].shape[0]
    protein_dict["chain_mask"] = torch.ones(L, dtype=torch.float32)
    fd = featurize(
        protein_dict,
        cutoff_for_score=8.0,
        use_atom_context=use_atom_context,
        number_of_ligand_atoms=ckpt["atom_context_num"],
        model_type="ligand_mpnn",
    )
    fd["batch_size"] = 1
    fd["symmetry_residues"] = [[]]
    # Force natural decoding order 0..L-1 so score() matches zdesign teacher-forcing deterministically.
    fd["randn"] = torch.linspace(1.0, 2.0, L)[None, :]

    t0 = time.perf_counter()
    with torch.no_grad():
        if backbone_only:
            # Unconditional backbone-only scoring: all edges are forward (mask_fw = mask_1D, mask_bw = 0).
            from model_utils import cat_neighbors_nodes
            h_V, h_E, E_idx = model.encode(fd)
            mask_1D = fd["mask"].view([1, L, 1, 1])
            h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_V), h_E, E_idx)
            h_EXV_enc = mask_1D * cat_neighbors_nodes(h_V, h_EX_enc, E_idx)
            for layer in model.decoder_layers:
                h_V = layer(h_V, h_EXV_enc, fd["mask"])
            logits = model.W_out(h_V)
            out = {"log_probs": torch.nn.functional.log_softmax(logits, dim=-1)}
        else:
            out = model.score(fd, use_sequence=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    n_ctx = int(protein_dict["Y_m"].sum().item())
    return out["log_probs"][0].numpy(), dt_ms, n_ctx


def run_zdesign(
    bin_path: Path,
    weights_path: Path,
    pdb_path: Path,
    backbone_only: bool,
    gpu: bool,
) -> tuple[np.ndarray, float, int]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump_path = Path(tf.name)
    try:
        cmd = [
            str(bin_path),
            "score",
            "--model",
            "ligandmpnn",
            "--weights",
            str(weights_path),
            "--input",
            str(pdb_path),
            "--dump-logprobs",
            str(dump_path),
            "--json",
            "--gpu" if gpu else "--cpu",
        ]
        if backbone_only:
            cmd.append("--backbone-only")
        t0 = time.perf_counter()
        out = subprocess.check_output(cmd, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        info = json.loads(out.strip().splitlines()[-1])
        arr = np.fromfile(dump_path, dtype=np.float32).reshape(info["length"], 21)
        return arr, info.get("time_ms", wall_ms), info.get("context_atoms", 0)
    finally:
        dump_path.unlink(missing_ok=True)


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> float:
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean((ref - got) ** 2)))
    cos = float(
        np.dot(ref.ravel(), got.ravel())
        / (np.linalg.norm(ref.ravel()) * np.linalg.norm(got.ravel()) + 1e-12)
    )
    print(f"  [{name}] shape={got.shape} max_abs_diff={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f}")
    return max_abs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("zig-out/bin/zdesign"))
    ap.add_argument("--repo", type=Path, default=Path.home() / ".cache/zdesign/LigandMPNN")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/ligandmpnn_v_32_010_25.pt",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/ligandmpnn_v_32_010_25.safetensors",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path.home() / ".cache/zdesign/LigandMPNN/inputs/1BC8.pdb",
    )
    ap.add_argument("--backbone-only", action="store_true")
    args = ap.parse_args()

    print(f"=== LigandMPNN Oracle (backbone_only={args.backbone_only}) ===")
    print(f"Input: {args.input}")
    ref, pt_ms, n_ctx_ref = run_oracle(args.repo, args.ckpt, args.input, args.backbone_only)
    print(f"  PyTorch CPU time: {pt_ms:.2f} ms (shape={ref.shape}, ctx_atoms={n_ctx_ref})")

    got_cpu, cpu_ms, n_ctx_cpu = run_zdesign(args.bin, args.weights, args.input, args.backbone_only, False)
    print(f"  zdesign CPU time: {cpu_ms:.2f} ms (ctx_atoms={n_ctx_cpu})")
    max_cpu = compare("CPU vs PyTorch", ref, got_cpu)

    got_gpu, gpu_ms, n_ctx_gpu = run_zdesign(args.bin, args.weights, args.input, args.backbone_only, True)
    print(f"  zdesign Metal time: {gpu_ms:.2f} ms (ctx_atoms={n_ctx_gpu})")
    max_gpu = compare("Metal vs PyTorch", ref, got_gpu)

    if max_cpu > 1e-4 or max_gpu > 1e-4:
        print(f"FAIL: max_abs_diff exceeded 1e-4 (cpu={max_cpu:.3e}, gpu={max_gpu:.3e})")
        sys.exit(1)
    print("PASS (< 1e-4 parity verified!)")


if __name__ == "__main__":
    main()
