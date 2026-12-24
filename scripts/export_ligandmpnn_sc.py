#!/usr/bin/env python3
"""Export official LigandMPNN side-chain packer (ligandmpnn_sc_v_32_002_16.pt) to SafeTensors (FP32)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_checkpoint(pt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    tensors: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            tensors[k] = v.detach().cpu().contiguous().to(torch.float32)

    meta = {
        "model": "ligandmpnn_sc",
        "num_edges": str(ckpt.get("num_edges", 32)),
        "noise_level": str(ckpt.get("noise_level", 0.02)),
        "atom_context_num": str(ckpt.get("atom_context_num", 16)),
        "hidden_dim": str(tensors["W_e.weight"].shape[0]),
        "num_encoder_layers": str(
            sum(1 for k in tensors if k.startswith("encoder_layers.") and k.endswith(".W1.weight"))
        ),
        "num_decoder_layers": str(
            sum(1 for k in tensors if k.startswith("decoder_layers.") and k.endswith(".W1.weight"))
        ),
        "num_context_layers": str(
            sum(
                1
                for k in tensors
                if k.startswith("context_encoder_layers.") and k.endswith(".W1.weight")
            )
        ),
        "num_mix": str(tensors["W_torsions.weight"].shape[0] // 12),
        "source": pt_path.name,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta)
    total_params = sum(t.numel() for t in tensors.values())
    print(f"Exported {len(tensors)} tensors ({total_params:,} params) -> {out_path} ({json.dumps(meta)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/ligandmpnn_sc_v_32_002_16.pt",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path.home() / ".cache/zdesign/weights/ligandmpnn_sc_v_32_002_16.safetensors",
    )
    args = ap.parse_args()
    export_checkpoint(args.input, args.output)


if __name__ == "__main__":
    main()
