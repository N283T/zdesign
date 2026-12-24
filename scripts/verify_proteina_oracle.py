#!/usr/bin/env python3
"""Verify zdesign Proteina 60M notri single-step velocity prediction vs official NVIDIA PyTorch."""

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


def run_oracle(repo_dir: Path, ckpt_path: Path, x_t: np.ndarray, t_val: float) -> tuple[np.ndarray, float]:
    sys.path.insert(0, str(repo_dir))
    # Lightweight stubs for unused modules imported by Proteina package init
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
    if "torch_scatter" not in sys.modules:
        ts = types.ModuleType("torch_scatter")
        ts.scatter_mean = lambda src, idx, dim=0, dim_size=None: src
        sys.modules["torch_scatter"] = ts
    if "loguru" not in sys.modules:
        lg = types.ModuleType("loguru")
        class _L:
            def info(self, *a, **k): pass
            def warning(self, *a, **k): pass
        lg.logger = _L()
        sys.modules["loguru"] = lg

    from proteinfoundation.nn.protein_transformer import ProteinTransformerAF3
    from proteinfoundation.nn import feature_factory as ff

    # Stub FoldEmbeddingSeqFeat.create_mapping since we only run unconditional null embeddings.
    orig_create = ff.FoldEmbeddingSeqFeat.create_mapping
    def _stub_mapping(self, _dir):
        self.class_mapping_C = {}
        self.class_mapping_A = {}
        self.class_mapping_T = {}
        self.num_classes_C = 5
        self.num_classes_A = 43
        self.num_classes_T = 1472
    ff.FoldEmbeddingSeqFeat.create_mapping = _stub_mapping

    try:
        import os
        os.environ.setdefault("DATA_PATH", "/tmp")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_nn = dict(ckpt["hyper_parameters"]["cfg_exp"]["model"]["nn"])
        model = ProteinTransformerAF3(**cfg_nn)
        sd = {k[3:]: v for k, v in ckpt["state_dict"].items() if k.startswith("nn.")}
        model.load_state_dict(sd, strict=True)
        model.eval()
    finally:
        ff.FoldEmbeddingSeqFeat.create_mapping = orig_create

    L = x_t.shape[0]
    batch = {
        "x_t": torch.from_numpy(x_t)[None, :, :],
        "t": torch.tensor([t_val], dtype=torch.float32),
        "mask": torch.ones((1, L), dtype=torch.bool),
    }
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(batch)["coors_pred"][0].numpy().astype(np.float32)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms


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
    ap.add_argument("--repo", type=Path, default=Path.home() / ".cache/zdesign/proteina")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/proteina_v1.3_DFS_60M_notri.ckpt",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/proteina_60m_notri.safetensors",
    )
    ap.add_argument("--length", type=int, default=64)
    ap.add_argument("--t", type=float, default=0.5)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    x_t = rng.standard_normal((args.length, 3), dtype=np.float32)
    x_t -= x_t.mean(axis=0, keepdims=True)

    print(f"=== Proteina 60M notri Single-Step Oracle (L={args.length}, t={args.t}) ===")
    ref, pt_ms = run_oracle(args.repo, args.ckpt, x_t, args.t)
    print(f"  PyTorch CPU time: {pt_ms:.2f} ms")

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_in, tempfile.NamedTemporaryFile(
        suffix=".bin", delete=False
    ) as tf_out_c, tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_out_g:
        in_p, out_c, out_g = Path(tf_in.name), Path(tf_out_c.name), Path(tf_out_g.name)
    try:
        x_t.tofile(in_p)
        cmd_base = [
            str(args.bin),
            "generate",
            "--weights",
            str(args.weights),
            "--length",
            str(args.length),
            "--oracle-xt",
            str(in_p),
            "--oracle-t",
            str(args.t),
            "--json",
        ]
        out_cpu_j = subprocess.check_output(cmd_base + ["--dump-vel", str(out_c), "--cpu"], text=True)
        cpu_ms = json.loads(out_cpu_j.strip().splitlines()[-1])["time_ms"]
        got_cpu = np.fromfile(out_c, dtype=np.float32).reshape(args.length, 3)
        print(f"  zdesign CPU time: {cpu_ms:.2f} ms")
        mc = compare("CPU vs PyTorch", ref, got_cpu)

        out_gpu_j = subprocess.check_output(cmd_base + ["--dump-vel", str(out_g), "--gpu"], text=True)
        gpu_ms = json.loads(out_gpu_j.strip().splitlines()[-1])["time_ms"]
        got_gpu = np.fromfile(out_g, dtype=np.float32).reshape(args.length, 3)
        print(f"  zdesign Metal time: {gpu_ms:.2f} ms")
        mg = compare("Metal vs PyTorch", ref, got_gpu)

        compare("CPU vs Metal", got_cpu, got_gpu)
        if mc > 1e-4 or mg > 1e-4:
            print(f"FAIL: max_abs_diff exceeded 1e-4 (cpu={mc:.3e}, gpu={mg:.3e})")
            sys.exit(1)
        print("PASS (< 1e-4 single-step velocity parity verified!)")
    finally:
        in_p.unlink(missing_ok=True)
        out_c.unlink(missing_ok=True)
        out_g.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
