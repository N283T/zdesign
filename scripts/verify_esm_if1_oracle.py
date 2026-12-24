#!/usr/bin/env python3
"""Verify zdesign ESM-IF1 log_probs parity vs official Meta facebookresearch/esm PyTorch."""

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
import torch.nn.functional as F


def load_esm_if1_from_local_ckpt(repo_dir: Path, ckpt_path: Path):
    sys.path.insert(0, str(repo_dir))
    # PyTorch builds without TorchScript (e.g. Python 3.15 nightly) remove torch.jit.script,
    # which torch_geometric imports only as a decorator on SelectOutput.
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]
    # Python 3.15 changed typing._eval_type signature expected by torch_geometric.inspector.
    import typing
    import inspect
    if "type_params" in inspect.signature(typing._eval_type).parameters:
        _orig_eval_type = typing._eval_type
        def _compat_eval_type(t, globalns, localns, type_params=(), **kwargs):
            return _orig_eval_type(t, globalns, localns, type_params, **kwargs)
        typing._eval_type = _compat_eval_type  # type: ignore[assignment]
    # biotite >= 1.0 renamed filter_backbone -> filter_peptide_backbone
    import biotite.structure as bs
    if not hasattr(bs, "filter_backbone") and hasattr(bs, "filter_peptide_backbone"):
        bs.filter_backbone = bs.filter_peptide_backbone  # type: ignore[attr-defined]
    import esm.pretrained as ep

    model_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, alphabet, model_state = ep._load_model_and_alphabet_core_v1(model_data)
    model.load_state_dict(model_state)
    model.eval()
    return model, alphabet


def run_oracle(repo_dir: Path, ckpt_path: Path, pdb_path: Path, chain: str) -> tuple[np.ndarray, float]:
    model, alphabet = load_esm_if1_from_local_ckpt(repo_dir, ckpt_path)
    from esm.inverse_folding.util import CoordBatchConverter, load_coords

    coords, seq = load_coords(str(pdb_path), chain)
    batch_converter = CoordBatchConverter(alphabet)
    batch_coords, confidence, _strs, tokens, padding_mask = batch_converter(
        [(coords, None, seq)], device="cpu"
    )
    prev_output_tokens = tokens[:, :-1]
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, _ = model.forward(batch_coords, padding_mask, confidence, prev_output_tokens)
        # append_eos=False in ESM-IF1 alphabet: tokens has shape [1, L+1], so prev_output_tokens
        # and logits have length L ([1, 35, L]).
        lp = F.log_softmax(logits[0].transpose(0, 1), dim=-1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return lp.numpy(), dt_ms


def run_zdesign(
    bin_path: Path,
    weights_path: Path,
    pdb_path: Path,
    chain: str,
    gpu: bool,
) -> tuple[np.ndarray, float]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump_path = Path(tf.name)
    try:
        cmd = [
            str(bin_path),
            "score",
            "--model",
            "esm_if1",
            "--weights",
            str(weights_path),
            "--input",
            str(pdb_path),
            "--chains",
            chain,
            "--dump-logprobs",
            str(dump_path),
            "--json",
            "--gpu" if gpu else "--cpu",
        ]
        t0 = time.perf_counter()
        out = subprocess.check_output(cmd, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        info = json.loads(out.strip().splitlines()[-1])
        arr = np.fromfile(dump_path, dtype=np.float32).reshape(info["length"], info["vocab"])
        return arr, info.get("time_ms", wall_ms)
    finally:
        dump_path.unlink(missing_ok=True)


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean((ref - got) ** 2)))
    cos = float(
        np.dot(ref.ravel(), got.ravel())
        / (np.linalg.norm(ref.ravel()) * np.linalg.norm(got.ravel()) + 1e-12)
    )
    print(f"  [{name}] shape={got.shape} max_abs_diff={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f}")
    return max_abs, rmse, cos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("zig-out/bin/zdesign"))
    ap.add_argument("--repo", type=Path, default=Path.home() / ".cache/zdesign/esm")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/esm_if1_gvp4_t16_142M_UR50.pt",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/esm_if1_gvp4_t16_142M_UR50.safetensors",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path.home() / ".cache/zdesign/ProteinMPNN/inputs/PDB_monomers/pdbs/5L33.pdb",
    )
    ap.add_argument("--chain", default="A")
    args = ap.parse_args()

    print("=== ESM-IF1 Oracle (esm_if1_gvp4_t16_142M_UR50) ===")
    print(f"Input: {args.input} (chain {args.chain})")
    ref, pt_ms = run_oracle(args.repo, args.ckpt, args.input, args.chain)
    print(f"  PyTorch CPU time: {pt_ms:.2f} ms (shape={ref.shape})")

    got_cpu, cpu_ms = run_zdesign(args.bin, args.weights, args.input, args.chain, False)
    print(f"  zdesign CPU time: {cpu_ms:.2f} ms")
    max_cpu, rmse_cpu, cos_cpu = compare("CPU vs PyTorch FP32", ref, got_cpu)

    got_gpu, gpu_ms = run_zdesign(args.bin, args.weights, args.input, args.chain, True)
    print(f"  zdesign Metal time: {gpu_ms:.2f} ms")
    max_gpu, rmse_gpu, cos_gpu = compare("Metal vs PyTorch FP32", ref, got_gpu)

    max_cg, rmse_cg, _ = compare("CPU vs Metal", got_cpu, got_gpu)

    # Note: ESM-IF1 is a 36-block (4x5 GVP + 8 Enc + 8 Dec) 142M-param model where PyTorch's
    # own FP32 vs FP64 divergence on 5L33 is max_abs=2.37e-2, rmse=9.24e-4.
    # Require rmse < 1e-4, cos > 0.999999, max_abs < 1e-3 vs PyTorch FP32, and CPU vs Metal < 1e-4.
    if (
        rmse_cpu > 1e-4
        or rmse_gpu > 1e-4
        or max_cpu > 1e-3
        or max_gpu > 1e-3
        or cos_cpu < 0.999999
        or cos_gpu < 0.999999
        or max_cg > 1e-4
    ):
        print(
            f"FAIL: cpu=(max={max_cpu:.3e}, rmse={rmse_cpu:.3e}) "
            f"gpu=(max={max_gpu:.3e}, rmse={rmse_gpu:.3e}) cpu_vs_gpu={max_cg:.3e}"
        )
        sys.exit(1)
    print("PASS (rmse < 1e-4, cos > 0.999999, max_abs < 1e-3 vs PyTorch FP32; CPU vs Metal < 1e-4)")


if __name__ == "__main__":
    main()
