#!/usr/bin/env python3
"""Export official Meta ESM-IF1 (esm_if1_gvp4_t16_142M_UR50.pt) to SafeTensors (FP32)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_checkpoint(pt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    args = ckpt.get("args")
    tensors: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.endswith("._float_tensor") or k.endswith(".version"):
            continue
        if v.is_floating_point():
            tensors[k] = v.detach().cpu().contiguous().to(torch.float32)

    meta = {
        "model": "esm_if1",
        "source": pt_path.name,
        "encoder_layers": str(getattr(args, "encoder_layers", 8)),
        "decoder_layers": str(getattr(args, "decoder_layers", 8)),
        "encoder_embed_dim": str(getattr(args, "encoder_embed_dim", 512)),
        "decoder_embed_dim": str(getattr(args, "decoder_embed_dim", 512)),
        "encoder_attention_heads": str(getattr(args, "encoder_attention_heads", 8)),
        "decoder_attention_heads": str(getattr(args, "decoder_attention_heads", 8)),
        "encoder_ffn_embed_dim": str(getattr(args, "encoder_ffn_embed_dim", 2048)),
        "decoder_ffn_embed_dim": str(getattr(args, "decoder_ffn_embed_dim", 2048)),
        "gvp_num_encoder_layers": str(getattr(args, "gvp_num_encoder_layers", 4)),
        "gvp_node_hidden_dim_scalar": str(getattr(args, "gvp_node_hidden_dim_scalar", 1024)),
        "gvp_node_hidden_dim_vector": str(getattr(args, "gvp_node_hidden_dim_vector", 256)),
        "gvp_edge_hidden_dim_scalar": str(getattr(args, "gvp_edge_hidden_dim_scalar", 32)),
        "gvp_edge_hidden_dim_vector": str(getattr(args, "gvp_edge_hidden_dim_vector", 1)),
        "gvp_top_k_neighbors": str(getattr(args, "gvp_top_k_neighbors", 30)),
        "gvp_eps": str(getattr(args, "gvp_eps", 1e-4)),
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
        default=Path.home() / ".cache/zdesign/weights/esm_if1_gvp4_t16_142M_UR50.pt",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/esm_if1_gvp4_t16_142M_UR50.safetensors",
    )
    args = ap.parse_args()
    export_checkpoint(args.input, args.output)


if __name__ == "__main__":
    main()
