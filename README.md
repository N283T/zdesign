# zdesign

Pure-Zig 0.17.1 protein sequence design and scoring suite with CPU (`NEON`/SIMD + macOS Accelerate AMX) and Apple Metal GPU acceleration (zero Xcode SDK required; runtime `dlopen` + MSL compilation with `fastMathEnabled = false`).

## Supported Models

1. **ProteinMPNN** (`dauparas/ProteinMPNN`)
   - Supports both vanilla (`v_48_020`) and soluble (`soluble_model_weights/v_48_020`) weights (and any `v_48_*` / `v_32_*` checkpoint with matching SafeTensors metadata).
   - Full `ProteinFeatures` (48-kNN on Cα, 25 inter-atomic pairs × 16-bin RBF across N/Cα/C/O/virtual-Cβ, ±32 relative sequence encoding + inter-chain bin), 3 `EncLayer` + 3 `DecLayer` blocks, exact `erf`-based GELU, `LayerNorm(eps=1e-5)`, scale 30.0.
   - Supports intra-chain residue-number gap preservation matching `parse_PDB_biounits` + `tied_featurize`.
   - Teacher-forced scoring, unconditional (`--backbone-only`) scoring, and autoregressive sequence design with temperature sampling and `--fixed-positions`.
2. **LigandMPNN** (`dauparas/LigandMPNN`)
   - Supports `ligandmpnn_v_32_010_25` and `ligandmpnn_v_32_020_25` (full protein + ligand/metal/nucleotide context graph).
   - Nearest `M=25` hetero context atoms per residue by Cβ² distance, 147-d periodic table one-hot (`Z`, group, period), 5 × 16-bin backbone-ligand RBF, 4 local-frame angle features, ligand-ligand 16-bin RBF edges, 2 × `DecLayerJ` + 2 × `DecLayer` context encoder, `V_C` + `V_C_norm`.
   - Reads hetero atoms directly from `.pdb` / `.cif` (optional `--ligand <resname>` filter) or appends heavy atoms from a V2000 SDF file via `--ligand-sdf <path>`.
3. **ESM-IF1** (`facebookresearch/esm`, `esm_if1_gvp4_t16_142M_UR50`, 141.7M params)
   - Full `GVPGraphEmbedding` (30-kNN on Cα, 16-bin RBF 0–20 Å, 16-d sinusoidal relative position, confidence RBF 0–1), 4-layer `GVPEncoder` (`n_message=3`, `vector_gate=True`, `eps=1e-8` inside GVP / `eps=1e-4` in `LayerNorm`), `GVPTransformerEncoder` (all 5 embedding components + unbiased `Normalize` + fairseq non-interleaved sinusoidal positional embeddings + 8 Pre-LN Transformer encoder layers), and `TransformerDecoder` (8 Pre-LN causal + cross-attention layers + output projection `[35, 512]`).
   - Teacher-forced scoring (`score`) and KV-cached N→C autoregressive sequence design (`design`).

## Open-Weight Model Survey (3rd Model Selection)

| Model | Params / Size | License / Access | Decision |
| --- | --- | --- | --- |
| **ESM-IF1** (`esm_if1_gvp4_t16_142M_UR50.pt`) | 141.7M (1.6 GB `.pt` w/ optimizer state; **540 MB** FP32 `.safetensors`) | MIT, ungated direct URL (`dl.fbaipublicfiles.com`) | **Selected.** Distinct GVP-GNN + Transformer Encoder-Decoder architecture complementing MPNN; high-impact inverse-folding baseline. |
| **ThermoMPNN** (`Kuhlman-Lab/ThermoMPNN`) | Compact ΔΔG head on frozen ProteinMPNN | MIT, ungated | Skipped as 3rd model because it shares the ProteinMPNN backbone rather than adding a distinct architecture (good future extension). |
| **AntiFold** (`oxpig/AntiFold`) | ~567 MB (fine-tuned ESM-IF1) | BSD-3, ungated | Shares the exact ESM-IF1 architecture implemented here; antibody weights can be loaded directly once exported. |
| **BoltzGen** (`boltzgen/boltzgen-1`) | ~1.93 GB core (5.6–9.5 GB full pipeline w/ Boltz-2/IF) | MIT, ungated | Deferred: full multi-modal diffusion + Pairformer + folding pipeline exceeds the compact single-tool scope. |
| **RFdiffusion3** (`RosettaCommons/foundry`) | ~1.7–5 GB | RosettaCommons / academic terms | Deferred: large all-atom denoising diffusion stack. |
| **Proteina / RFD4-Proteina** (`nvidia/NV-Proteina-*`) | ~1.5–6.5 GB | NVIDIA license (non-commercial on v1 / registration terms on some variants) | Deferred: larger flow-matching architecture and stricter licensing than ESM-IF1. |
| **FrameDiff / FrameFlow** (`microsoft/protein-frame-flow`) | Compact SE(3) backbone generator | MIT, ungated | Deferred: unconditional/motif backbone generation rather than sequence design/scoring. |

## Weight Export (Python via `uv`, cached in `~/.cache/zdesign/weights/`)

Weights are never committed to this repo. Export official checkpoints to FP32 SafeTensors:

```bash
uv run --with torch --with numpy --with safetensors python3 scripts/export_proteinmpnn.py
uv run --with torch --with numpy --with safetensors python3 scripts/export_proteinmpnn.py \
  --input ~/.cache/zdesign/ProteinMPNN/soluble_model_weights/v_48_020.pt \
  --output ~/.cache/zdesign/weights/solublempnn_v_48_020.safetensors
uv run --with torch --with numpy --with safetensors python3 scripts/export_ligandmpnn.py
uv run --with torch --with numpy --with safetensors python3 scripts/export_esm_if1.py
```

## Build & Verify

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

Verify parity against official PyTorch oracles:

```bash
uv run --with torch --with numpy python3 scripts/verify_proteinmpnn_oracle.py \
  --input ~/.cache/zdesign/ProteinMPNN/inputs/PDB_monomers/pdbs/5L33.pdb
uv run --with torch --with numpy python3 scripts/verify_proteinmpnn_oracle.py \
  --input ~/.cache/zdock/matcha_repo/tests/data/complexes/1HVY_D16/1HVY_D16_protein.pdb
uv run --with torch --with numpy --with prody python3 scripts/verify_ligandmpnn_oracle.py
uv run --with torch --with numpy --with scipy --with biotite --with torch-geometric \
  python3 scripts/verify_esm_if1_oracle.py
```

## Measured Parity & Performance (Apple M5 Ultra, 64 GPU cores, 96 GiB)

All timings below are single-process inference times excluding model load (FP32, Metal `fastMathEnabled = false`).

### Oracle Parity vs Official PyTorch

| Model | Structure | Shape | Backend | `max_abs_diff` | `RMSE` | `cos` | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| ProteinMPNN (vanilla `v_48_020`) | `5L33.pdb` | `(106, 21)` | CPU | `2.670e-05` | `4.718e-06` | `1.00000000` | PASS (`< 1e-4`) |
| ProteinMPNN (vanilla `v_48_020`) | `5L33.pdb` | `(106, 21)` | Metal | `2.480e-05` | `4.660e-06` | `1.00000012` | PASS (`< 1e-4`) |
| ProteinMPNN (backbone-only) | `5L33.pdb` | `(106, 21)` | CPU | `2.956e-05` | `4.843e-06` | `0.99999988` | PASS (`< 1e-4`) |
| ProteinMPNN (backbone-only) | `5L33.pdb` | `(106, 21)` | Metal | `2.718e-05` | `4.826e-06` | `0.99999988` | PASS (`< 1e-4`) |
| SolubleMPNN (`v_48_020`) | `5L33.pdb` | `(106, 21)` | CPU | `2.241e-05` | `4.043e-06` | `1.00000000` | PASS (`< 1e-4`) |
| SolubleMPNN (`v_48_020`) | `5L33.pdb` | `(106, 21)` | Metal | `2.146e-05` | `4.089e-06` | `0.99999994` | PASS (`< 1e-4`) |
| ProteinMPNN (vanilla `v_48_020`) | `1HVY_D16_protein.pdb` (4 chains, 4 gaps) | `(1148, 21)` | CPU | `5.293e-05` | `5.535e-06` | `1.00000000` | PASS (`< 1e-4`) |
| ProteinMPNN (vanilla `v_48_020`) | `1HVY_D16_protein.pdb` (4 chains, 4 gaps) | `(1148, 21)` | Metal | `4.435e-05` | `5.494e-06` | `1.00000012` | PASS (`< 1e-4`) |
| LigandMPNN (`v_32_010_25`) | `1BC8.pdb` (DNA + 2 Zn, 406 ctx atoms) | `(93, 21)` | CPU | `1.144e-05` | `1.809e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN (`v_32_010_25`) | `1BC8.pdb` (DNA + 2 Zn, 406 ctx atoms) | `(93, 21)` | Metal | `9.298e-06` | `1.688e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN (backbone-only) | `1BC8.pdb` (406 ctx atoms) | `(93, 21)` | CPU | `9.298e-06` | `1.802e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN (backbone-only) | `1BC8.pdb` (406 ctx atoms) | `(93, 21)` | Metal | `9.060e-06` | `1.691e-06` | `0.99999988` | PASS (`< 1e-4`) |
| ESM-IF1 (`gvp4_t16_142M_UR50`) | `5L33.pdb` (chain A) | `(106, 35)` | CPU vs PyTorch FP32 | `6.142e-04` | `6.883e-05` | `1.00000000` | PASS* |
| ESM-IF1 (`gvp4_t16_142M_UR50`) | `5L33.pdb` (chain A) | `(106, 35)` | Metal vs PyTorch FP32 | `6.065e-04` | `6.776e-05` | `1.00000012` | PASS* |
| ESM-IF1 (`gvp4_t16_142M_UR50`) | `5L33.pdb` (chain A) | `(106, 35)` | CPU vs Metal | `7.248e-05` | `1.290e-05` | `1.00000012` | PASS (`< 1e-4`) |

*\*On ESM-IF1 (36 stacked blocks: 4×5 GVP + 8 Enc + 8 Dec, 141.7M params), PyTorch's own FP32 vs FP64 divergence on `5L33.pdb` is `max_abs_diff = 2.369e-02`, `RMSE = 9.244e-04`. Against PyTorch FP64, `zdesign` matches slightly closer than PyTorch FP32 itself (`CPU max_abs = 2.345e-02`, `Metal max_abs = 2.344e-02`, `RMSE = 9.15e-04`).*

### Scoring Runtime Comparison (ms)

| Model | Structure | PyTorch CPU | `zdesign` CPU | `zdesign` Metal | Metal Speedup vs `zdesign` CPU | Metal Speedup vs PyTorch CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ProteinMPNN | `5L33.pdb` (`L=106`) | 46.74 | 50.09 | **15.32** | 3.27× | 3.05× |
| ProteinMPNN | `1HVY_D16_protein.pdb` (`L=1148`) | 270.93 | 538.29 | **117.04** | 4.60× | 2.31× |
| LigandMPNN | `1BC8.pdb` (`L=93`, 406 ctx) | 74.03 | 174.35 | **37.16** | 4.69× | 1.99× |
| LigandMPNN | `1HVY_D16` + SDF (`L=1148`, 32 ctx) | — | 1758.77 | **393.18** | 4.47× | — |
| ESM-IF1 | `5L33.pdb` (`L=106`) | **145.17** | 222.70 | 198.83 | 1.12× | 0.73× |
| ESM-IF1 | `1ilh.cif` (`L=270`) | — | 626.90 | **424.30** | 1.48× | — |

## CLI Usage

```bash
# Score with ProteinMPNN (Metal GPU)
zdesign score --model proteinmpnn --input protein.pdb --gpu --json

# Score with LigandMPNN (mmCIF + ligand filter)
zdesign score --model ligandmpnn --input 1ilh.cif --ligand SRL --gpu --json

# Score with LigandMPNN (PDB + external V2000 SDF)
zdesign score --model ligandmpnn --input 1HVY_D16_protein.pdb --ligand-sdf 1HVY_D16_ligand_start_conf.sdf --gpu

# Design sequences with fixed active-site positions
zdesign design --model ligandmpnn --input 1ilh.cif --ligand SRL --fixed-positions A1-10 --num-seqs 4 --temp 0.1 --seed 42 --gpu

# Score & design with ESM-IF1
zdesign score --model esm_if1 --input 5L33.pdb --chains A --gpu --json
zdesign design --model esm_if1 --input 5L33.pdb --chains A --num-seqs 2 --temp 0.1 --seed 42
```

## Honest Caveats & Limitations

- **ESM-IF1 GVP layers run on CPU:** Only the 16 Transformer encoder/decoder layers (which dominate for longer chains) execute on Metal; the 4-layer GVP message-passing graph encoder still executes on CPU via Accelerate AMX, which limits Metal speedup on short chains (`L=106`).
- **Linear Metal kernels are naive 1-thread-per-output FP32:** Using `simdgroup_float8x8` tiled GEMMs would accelerate large `L` further while maintaining FP32 accumulation precision.
- **Autoregressive `design` decoding runs on CPU:** Scoring encodes and decodes in batched Metal command buffers; `design` runs single-token decoding steps on CPU (KV-cached for ESM-IF1, per-node message update for MPNN).
- **LigandMPNN side-chain packer (`ligandmpnn_sc_v_32_002_16.pt`) is not yet implemented;** only sequence scoring and design models (`v_32_010_25`, `v_32_020_25`) are supported.
- **Unconditional (`--backbone-only`) scoring vs LigandMPNN `score(use_sequence=False)`:** `zdesign --backbone-only` matches `ProteinMPNN.unconditional_probs()` (all edges forward, `mask_fw = mask_1D`, `mask_bw = 0`), not `LigandMPNN.score(use_sequence=False)` which masks out backward neighbors using a random `decoding_order`.
- **Single-chain vs multi-chain ESM-IF1:** `zdesign` matches `facebookresearch/esm`'s standard single-chain `CoordBatchConverter` behavior (including its `+inf` padding quirk where `padding_mask` is `False` and `confidence` is `0.0` at the sentinel ends). Multi-chain gap-token insertion (`multichain_util.py`) is not yet implemented.
- **Python 3.15 oracle note:** Official `esm.inverse_folding` imports `torch_geometric` and legacy `biotite.structure.filter_backbone`; `scripts/verify_esm_if1_oracle.py` applies lightweight runtime shims so it runs cleanly on current `uv` Python toolchains without modifying upstream repos.
