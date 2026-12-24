#!/usr/bin/env python3
"""Export NVIDIA Proteina 60M notri checkpoint to SafeTensors (FP32)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_checkpoint(ckpt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    cfg = ckpt["hyper_parameters"]["cfg_exp"]["model"]["nn"]
    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if v.is_floating_point():
            tensors[k] = v.detach().cpu().contiguous().to(torch.float32)

    meta = {
        "model": "proteina",
        "source": ckpt_path.name,
        "token_dim": str(cfg["token_dim"]),
        "nlayers": str(cfg["nlayers"]),
        "nheads": str(cfg["nheads"]),
        "dim_cond": str(cfg["dim_cond"]),
        "pair_repr_dim": str(cfg["pair_repr_dim"]),
        "t_emb_dim": str(cfg["t_emb_dim"]),
        "idx_emb_dim": str(cfg["idx_emb_dim"]),
        "fold_emb_dim": str(cfg["fold_emb_dim"]),
        "num_registers": str(cfg["num_registers"]),
        "xt_pair_dist_dim": str(cfg["xt_pair_dist_dim"]),
        "x_sc_pair_dist_dim": str(cfg["x_sc_pair_dist_dim"]),
        "seq_sep_dim": str(cfg["seq_sep_dim"]),
        "target_pred": str(ckpt["hyper_parameters"]["cfg_exp"]["model"].get("target_pred", "v")),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta)
    total_params = sum(t.numel() for t in tensors.values())
    print(f"Exported {len(tensors)} tensors ({total_params:,} params) -> {out_path}")
    print(f"Metadata: {json.dumps(meta)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/proteina_v1.3_DFS_60M_notri.ckpt",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/proteina_60m_notri.safetensors",
    )
    args = ap.parse_args()
    export_checkpoint(args.input, args.output)


if __name__ == "__main__":
    main()
