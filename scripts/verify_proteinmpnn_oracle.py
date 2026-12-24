#!/usr/bin/env python3
"""Verify zdesign ProteinMPNN log_probs parity vs official dauparas/ProteinMPNN PyTorch."""

from __future__ import annotations

import argparse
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
) -> tuple[np.ndarray, float]:
    sys.path.insert(0, str(repo_dir))
    from protein_mpnn_utils import ProteinMPNN, parse_PDB, tied_featurize

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=ckpt["num_edges"],
        augment_eps=0.0,
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pdb_dict_list = parse_PDB(str(pdb_path))
    batch = [pdb_dict_list[0]]
    (
        X,
        S,
        mask,
        lengths,
        chain_M,
        chain_encoding_all,
        _letter_list,
        _visible_list,
        _masked_list,
        _masked_chain_len,
        _chain_M_pos,
        _omit_AA_mask,
        residue_idx,
        *_rest,
    ) = tied_featurize(batch, "cpu", None)

    # Filter out missing-residue gap slots (mask == 0) so shapes match parsed residues cleanly.
    L = X.shape[1]
    order = torch.arange(L, dtype=torch.long)[None, :]
    t0 = time.perf_counter()
    with torch.no_grad():
        if backbone_only:
            lp = model.unconditional_probs(X, mask, residue_idx, chain_encoding_all)
        else:
            lp = model(
                X,
                S,
                mask,
                chain_M,
                residue_idx,
                chain_encoding_all,
                randn=torch.zeros(1, L),
                use_input_decoding_order=True,
                decoding_order=order,
            )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    valid = mask[0].numpy() > 0.5
    return lp[0].numpy()[valid], dt_ms


def run_zdesign(
    bin_path: Path,
    weights_path: Path,
    pdb_path: Path,
    backbone_only: bool,
    gpu: bool,
    model_name: str,
) -> tuple[np.ndarray, float]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump_path = Path(tf.name)
    try:
        cmd = [
            str(bin_path),
            "score",
            "--model",
            model_name,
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
        import json

        info = json.loads(out.strip().splitlines()[-1])
        arr = np.fromfile(dump_path, dtype=np.float32).reshape(info["length"], 21)
        return arr, info["time_ms"] if "time_ms" in info else wall_ms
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
    ap.add_argument("--repo", type=Path, default=Path.home() / ".cache/zdesign/ProteinMPNN")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/zdesign/ProteinMPNN/vanilla_model_weights/v_48_020.pt",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/proteinmpnn_v_48_020.safetensors",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path.home() / ".cache/zdock/matcha_repo/tests/data/complexes/1HVY_D16/1HVY_D16_protein.pdb",
    )
    ap.add_argument("--model-name", default="proteinmpnn")
    ap.add_argument("--backbone-only", action="store_true")
    args = ap.parse_args()

    print(f"=== ProteinMPNN Oracle ({args.model_name}, backbone_only={args.backbone_only}) ===")
    print(f"Input: {args.input}")
    ref, pt_ms = run_oracle(args.repo, args.ckpt, args.input, args.backbone_only)
    print(f"  PyTorch CPU time: {pt_ms:.2f} ms (shape={ref.shape})")

    got_cpu, cpu_ms = run_zdesign(args.bin, args.weights, args.input, args.backbone_only, False, args.model_name)
    print(f"  zdesign CPU time: {cpu_ms:.2f} ms")
    max_cpu = compare("CPU vs PyTorch", ref, got_cpu)

    got_gpu, gpu_ms = run_zdesign(args.bin, args.weights, args.input, args.backbone_only, True, args.model_name)
    print(f"  zdesign Metal time: {gpu_ms:.2f} ms")
    max_gpu = compare("Metal vs PyTorch", ref, got_gpu)

    if max_cpu > 1e-4 or max_gpu > 1e-4:
        print(f"FAIL: max_abs_diff exceeded 1e-4 (cpu={max_cpu:.3e}, gpu={max_gpu:.3e})")
        sys.exit(1)
    print("PASS (< 1e-4 parity verified!)")


if __name__ == "__main__":
    main()
