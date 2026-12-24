# zdesign

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595740.svg)](https://doi.org/10.5281/zenodo.25595740)

Pure-Zig 0.17.1 protein sequence design, sidechain packing, and *de novo* backbone generation suite with CPU (`NEON`/SIMD + macOS Accelerate AMX) and Apple Metal GPU acceleration (zero Xcode SDK required; runtime `dlopen` + MSL compilation with `fastMathEnabled = false`). **Platform focus:** GPU acceleration and kernel tuning currently prioritize **macOS / Apple Silicon (Metal)**; the CPU backend runs cross-platform.

## Supported Models

1. **ProteinMPNN** (`dauparas/ProteinMPNN`)
   - Supports both vanilla (`v_48_020`) and soluble (`soluble_model_weights/v_48_020`) weights (and any `v_48_*` / `v_32_*` checkpoint with matching SafeTensors metadata).
   - Full `ProteinFeatures` (48-kNN on Cα, 25 inter-atomic pairs × 16-bin RBF across N/Cα/C/O/virtual-Cβ, ±32 relative sequence encoding + inter-chain bin), 3 `EncLayer` + 3 `DecLayer` blocks, exact `erf`-based GELU, `LayerNorm(eps=1e-5)`, scale 30.0.
   - Preserves intra-chain residue-number gaps matching `parse_PDB_biounits` + `tied_featurize`.
   - Teacher-forced scoring, unconditional (`--backbone-only`) scoring, and autoregressive sequence design with temperature sampling and `--fixed-positions`.
2. **LigandMPNN** (`dauparas/LigandMPNN`)
   - Sequence scoring/design (`ligandmpnn_v_32_010_25`, `ligandmpnn_v_32_020_25`): nearest `M=25` hetero context atoms per residue by Cβ² distance, 147-d periodic table one-hot (`Z`, group, period), 5 × 16-bin backbone-ligand RBF, 4 local-frame angle features, ligand-ligand 16-bin RBF edges, 2 × `DecLayerJ` + 2 × `DecLayer` context encoder, `V_C` + `V_C_norm`.
   - **All-atom sidechain packer** (`ligandmpnn_sc_v_32_002_16`, `zdesign pack` and `--pack-sidechains`): 32-kNN graph (`0–20 Å` RBF), `M=16` context atoms, 14×14×16 sidechain RBF + 42-d AA pair features (`3178 -> 128`), 14×16×(16+120) protein-ligand features (`136 -> 16 -> 3584 -> 128`), 3 `DecLayer` blocks predicting 4 χ angles × 3 von Mises mixture components `(mean, conc = 0.1 + softplus(raw), mix_logits)`, plus exact OpenFold SE(3) `make_transform_from_reference` / `torsion_angles_to_frames` / `frames_and_literature_positions_to_atom14_pos` coordinate reconstruction emitting complete all-atom `.pdb` files (preserving original hetero context atoms with element symbols).
   - Reads hetero atoms directly from `.pdb` / `.cif` (optional `--ligand <resname>` filter) or appends heavy atoms from a V2000 SDF file via `--ligand-sdf <path>`.
3. **ESM-IF1** (`facebookresearch/esm`, `esm_if1_gvp4_t16_142M_UR50`, 141.7M params)
   - Full `GVPGraphEmbedding` (30-kNN on Cα, 16-bin RBF 0–20 Å, 16-d sinusoidal relative position, confidence RBF 0–1), 4-layer `GVPEncoder` (`n_message=3`, `vector_gate=True`, `eps=1e-8` inside GVP / `eps=1e-4` in `LayerNorm`), `GVPTransformerEncoder` (all 5 embedding components + unbiased `Normalize` + fairseq non-interleaved sinusoidal positional embeddings + 8 Pre-LN Transformer encoder layers), and `TransformerDecoder` (8 Pre-LN causal + cross-attention layers + output projection `[35, 512]`).
   - **Metal GPU acceleration** runs all 4 `GVPConvLayer` message-passing and feedforward blocks plus all 16 Transformer encoder/decoder layers using 32×32 tiled `simdgroup_float8x8` FP32 GEMMs (`gemm_nt_sg_f32`).
4. **Proteina 60M `notri`** (`nvidia/NV-Proteina-60M-v1`, `proteina_v1.3_DFS_60M_notri.ckpt`, 58.9M params, `zdesign generate`)
   - Pure-Zig + Metal AF3-style unconditional flow-matching Cα backbone generator (`ProteinTransformerAF3`: 12 layers, `token_dim=512`, `nheads=12`, `head_dim=42`, `pair_repr_dim=196`, `dim_cond=128`, `num_registers=10`, QK-LN, SwiGLU, pair-biased gated MHA, AdaLN, self-conditioning, `v`-prediction).
   - Entire 12-layer Transformer trunk runs in a single Metal `MTLCommandBuffer` using `simdgroup_float8x8` FP32 GEMMs.
   - Supports both log-schedule (`p=2.0`) SDE (`sc`, `gt="1/t"`, default `--noise-scale 0.45`) and ODE (`--ode`) sampling, outputting poly-ALA backbone PDBs via trans-peptide plane reconstruction (`CA-C = 1.525 Å`, `C-N = 1.329 Å`, `N-CA = 1.458 Å`, `C=O = 1.231 Å`, `ω = 180°`; mean error on real `5L33.pdb`: `N = 0.18 Å`, `C = 0.24 Å`, `|C-N| = 1.327 Å`).

## Open-Weight Model Survey

| Model | Params / Size | License / Access | Decision |
| --- | --- | --- | --- |
| **ESM-IF1** (`esm_if1_gvp4_t16_142M_UR50.pt`) | 141.7M (540 MB FP32 `.safetensors`) | MIT, ungated (`dl.fbaipublicfiles.com`) | **Selected (inverse folding).** Distinct GVP-GNN + Transformer Encoder-Decoder architecture. |
| **Proteina 60M `notri`** (`proteina_v1.3_DFS_60M_notri.ckpt`) | 58.9M (675 MB `.ckpt`) | Ungated HF (`nvidia/NV-Proteina-60M-v1`) | **Selected (*de novo* backbone gen).** Clean AF3-style flow-matching Transformer without triangle updates; fast single-CB Metal execution. *(Check NVIDIA model license terms before commercial deployment.)* |
| **FoldFlow / FrameFlow** (`foldflow-ot.pth`, `ff2_base.pth`) | 70–85 MB | MIT, ungated | Skipped in favor of Proteina 60M's stronger AF3-style Transformer architecture and unconditional log-schedule flow matching. |
| **RFdiffusion** (`Base_ckpt.pt`) | 483 MB | BSD-3, ungated | Skipped as backbone generator because Proteina's Transformer avoids SE(3) IPA overhead and maps cleanly to Metal `simdgroup_float8x8`. |
| **ThermoMPNN / AntiFold** | Compact | MIT / BSD-3, ungated | Share ProteinMPNN / ESM-IF1 architectures respectively (good future weight-only extensions). |
| **BoltzGen / RFdiffusion3** | ~1.7–9.5 GB | MIT / academic terms | Deferred: large multi-modal all-atom diffusion stacks exceeding single-tool scope. |

## Weight Export (Python via `uv`, cached in `~/.cache/zdesign/weights/`)

Weights are never committed to this repo. Export official checkpoints to FP32 SafeTensors:

```bash
uv run --with torch --with numpy --with safetensors python3 scripts/export_proteinmpnn.py
uv run --with torch --with numpy --with safetensors python3 scripts/export_proteinmpnn.py \
  --input ~/.cache/zdesign/ProteinMPNN/soluble_model_weights/v_48_020.pt \
  --output ~/.cache/zdesign/weights/solublempnn_v_48_020.safetensors
uv run --with torch --with numpy --with safetensors python3 scripts/export_ligandmpnn.py
uv run --with torch --with numpy --with safetensors python3 scripts/export_ligandmpnn_sc.py
uv run --with torch --with numpy --with safetensors python3 scripts/export_esm_if1.py
uv run --with torch --with numpy --with safetensors python3 scripts/export_proteina.py
```

## Build & Verify

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

Verify parity against official PyTorch oracles (exact pinned `uv run --with ...` dependencies):

```bash
uv run --with torch --with numpy python3 scripts/verify_proteinmpnn_oracle.py \
  --input ~/.cache/zdesign/ProteinMPNN/inputs/PDB_monomers/pdbs/5L33.pdb
uv run --with torch --with numpy python3 scripts/verify_proteinmpnn_oracle.py \
  --input ~/.cache/zdock/matcha_repo/tests/data/complexes/1HVY_D16/1HVY_D16_protein.pdb
uv run --with torch --with numpy --with prody python3 scripts/verify_ligandmpnn_oracle.py
uv run --with torch --with numpy --with prody --with biopython --with ml-collections \
  python3 scripts/verify_packer_oracle.py
uv run --with torch --with numpy --with scipy --with biotite --with torch-geometric \
  python3 scripts/verify_esm_if1_oracle.py
uv run --with torch --with numpy --with einops --with omegaconf --with scipy --with biopython \
  python3 scripts/verify_proteina_oracle.py
```

## Measured Parity & Performance (Apple M5 Ultra, 64 GPU cores, 96 GiB)

All timings below are single-process inference times excluding model load (FP32, Metal `fastMathEnabled = false`).

### Oracle Parity vs Official PyTorch

| Model | Structure / Input | Output / Shape | Backend | `max_abs_diff` | `RMSE` | `cos` | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| ProteinMPNN (vanilla `v_48_020`) | `5L33.pdb` | `(106, 21)` | CPU | `2.670e-05` | `4.718e-06` | `1.00000000` | PASS (`< 1e-4`) |
| ProteinMPNN (vanilla `v_48_020`) | `5L33.pdb` | `(106, 21)` | Metal | `2.480e-05` | `4.660e-06` | `1.00000012` | PASS (`< 1e-4`) |
| ProteinMPNN (backbone-only) | `5L33.pdb` | `(106, 21)` | CPU | `2.956e-05` | `4.843e-06` | `0.99999988` | PASS (`< 1e-4`) |
| ProteinMPNN (backbone-only) | `5L33.pdb` | `(106, 21)` | Metal | `2.718e-05` | `4.826e-06` | `0.99999988` | PASS (`< 1e-4`) |
| SolubleMPNN (`v_48_020`) | `5L33.pdb` | `(106, 21)` | CPU | `2.241e-05` | `4.043e-06` | `1.00000000` | PASS (`< 1e-4`) |
| SolubleMPNN (`v_48_020`) | `5L33.pdb` | `(106, 21)` | Metal | `2.146e-05` | `4.089e-06` | `0.99999994` | PASS (`< 1e-4`) |
| ProteinMPNN (vanilla `v_48_020`) | `1HVY_D16_protein.pdb` (4 chains, 4 gaps) | `(1148, 21)` | CPU | `5.293e-05` | `5.535e-06` | `1.00000000` | PASS (`< 1e-4`) |
| ProteinMPNN (vanilla `v_48_020`) | `1HVY_D16_protein.pdb` (4 chains, 4 gaps) | `(1148, 21)` | Metal | `4.435e-05` | `5.494e-06` | `1.00000012` | PASS (`< 1e-4`) |
| LigandMPNN (`v_32_010_25`) | `1BC8.pdb` (DNA + 2 Zn, 406 ctx) | `(93, 21)` | CPU | `1.144e-05` | `1.809e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN (`v_32_010_25`) | `1BC8.pdb` (DNA + 2 Zn, 406 ctx) | `(93, 21)` | Metal | `9.298e-06` | `1.688e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN (backbone-only) | `1BC8.pdb` (406 ctx) | `(93, 21)` | CPU | `9.298e-06` | `1.802e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN (backbone-only) | `1BC8.pdb` (406 ctx) | `(93, 21)` | Metal | `9.060e-06` | `1.691e-06` | `0.99999988` | PASS (`< 1e-4`) |
| LigandMPNN Packer (`sc_v_32_002_16`) | `1BC8.pdb` (shared `init_xyz14`) | `mean (93, 4, 3)` | CPU | `7.391e-06` | `6.759e-07` | `1.00000012` | PASS (`< 1e-4`) |
| LigandMPNN Packer (`sc_v_32_002_16`) | `1BC8.pdb` (shared `init_xyz14`) | `mix_logits (93, 4, 3)` | CPU | `1.290e-05` | `2.255e-06` | `1.00000000` | PASS (`< 1e-4`) |
| LigandMPNN Packer (`sc_v_32_002_16`) | `1BC8.pdb` (shared `init_xyz14`) | `conc (93, 4, 3)` | CPU | `1.045e-03`† | `9.404e-05` | `1.00000000` | PASS† (`rel=1.555e-04`) |
| ESM-IF1 (`gvp4_t16_142M_UR50`) | `5L33.pdb` (chain A) | `(106, 35)` | CPU vs PyTorch FP32 | `6.142e-04` | `6.883e-05` | `1.00000000` | PASS* |
| ESM-IF1 (`gvp4_t16_142M_UR50`) | `5L33.pdb` (chain A) | `(106, 35)` | Metal vs PyTorch FP32 | `6.123e-04` | `6.799e-05` | `1.00000012` | PASS* |
| ESM-IF1 (`gvp4_t16_142M_UR50`) | `5L33.pdb` (chain A) | `(106, 35)` | CPU vs Metal | `8.011e-05` | `1.367e-05` | `1.00000012` | PASS (`< 1e-4`) |
| Proteina 60M `notri` (1-step `v`) | `L=64, t=0.5` | `(64, 3)` | CPU vs PyTorch | `6.437e-06` | `1.742e-06` | `1.00000000` | PASS (`< 1e-4`) |
| Proteina 60M `notri` (1-step `v`) | `L=64, t=0.5` | `(64, 3)` | Metal vs PyTorch | `4.768e-06` | `1.157e-06` | `1.00000000` | PASS (`< 1e-4`) |
| Proteina 60M `notri` (1-step `v`) | `L=64, t=0.5` | `(64, 3)` | CPU vs Metal | `4.053e-06` | `1.328e-06` | `1.00000000` | PASS (`< 1e-4`) |

*\*On ESM-IF1 (36 stacked blocks: 4×5 GVP + 8 Enc + 8 Dec, 141.7M params), PyTorch's own FP32 vs FP64 divergence on `5L33.pdb` is `max_abs_diff = 2.369e-02`, `RMSE = 9.244e-04`. Against PyTorch FP64, `zdesign` matches slightly closer than PyTorch FP32 itself (`CPU max_abs = 2.345e-02`, `Metal max_abs = 2.344e-02`, `RMSE = 9.15e-04`).*

*†In `ligandmpnn_sc_v_32_002_16`, `concentration = 0.1 + softplus(raw)` reaches `466.91` (`mean = 25.76`); the `W_torsions` concentration rows have mean L2 norm `29.82` (max weight `16.49`), which is **23.4×** larger than the `mean` rows (`1.27`). At the maximum absolute error (`1.045e-03`), `ref = 94.2952` vs `zig = 94.2942` (`rel = 1.108e-05`); worst relative error `max(|ref - got| / max(|ref|, 1))` across all `93×4×3` entries is `1.555e-04` (`ref = 1.0314` vs `zig = 1.0316`).*

### Runtime Comparison (ms)

| Model | Structure / Input | PyTorch CPU | `zdesign` CPU | `zdesign` Metal | Metal vs `zdesign` CPU | Metal vs PyTorch CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ProteinMPNN | `5L33.pdb` (`L=106`) | 46.74 | 50.09 | **15.32** | 3.27× | 3.05× |
| ProteinMPNN | `1HVY_D16_protein.pdb` (`L=1148`) | 270.93 | 538.29 | **117.04** | 4.60× | 2.31× |
| LigandMPNN | `1BC8.pdb` (`L=93`, 406 ctx) | 74.03 | 174.35 | **37.16** | 4.69× | 1.99× |
| LigandMPNN | `1HVY_D16` + SDF (`L=1148`, 32 ctx) | — | 1758.77 | **393.18** | 4.47× | — |
| LigandMPNN Packer (1 step) | `1BC8.pdb` (`L=93`, 406 ctx) | 253.99 | **115.80** | — | — | **2.19×** (CPU) |
| LigandMPNN Packer (2 steps) | `1HVY_D16` + SDF (`L=1148`, 9,272 atoms) | — | 1674.12 | — | — | — |
| ESM-IF1 | `5L33.pdb` (`L=106`) | 139.59 | 239.96 | **100.06** | **2.40×** | **1.40×** |
| ESM-IF1 | `1ilh.cif` (`L=270`) | — | 606.19 | **199.31** | **3.04×** | — |
| Proteina 60M `notri` (1 step) | `L=64, t=0.5` | 93.71 | 335.22 | **40.26** | **8.33×** | **2.33×** |

### Zero-Python *De Novo* Design Self-Consistency (`zdesign generate` → `zdesign design` → `zfold`)

Full end-to-end pure-Zig + Metal pipeline: Proteina 60M `notri` backbone generation (`zdesign generate --gpu`) → ProteinMPNN sequence design (`--num-seqs 4 --temp 0.1 --seed 42 --gpu`) → single-sequence refolding with `../zfold/zig-out/bin/zfold` (`esmfold2`, plus `af2` cross-check).

| Run | Length | Steps / Mode | Gen Time | Cα–Cα (Å) | Refolder | `scRMSD` (4 seqs, Å) | Best `scRMSD` (Å) | Mean pLDDT |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| `60_sde400` (`seed=7`) | 60 | 400 / SDE (`0.45`) | 8.10 s | `3.842 ± 0.131` | `esmfold2` | `0.724, 0.966, 0.992, 0.678` | **0.678** (`d4`) | 94.3 (87.1–94.3) |
| `60_sde400` (`d4` xcheck) | 60 | 400 / SDE (`0.45`) | — | — | `af2` (single-seq) | `0.862` | **0.862** | 87.9 |
| `80_sde400` (`seed=42`) | 80 | 400 / SDE (`0.45`) | 10.34 s | `3.862 ± 0.115` | `esmfold2` | `1.949, 2.099, 2.324, 2.530` | **1.949** (`d1`) | 83.8 (82.4–85.0) |
| `60_ode` (`seed=7`) | 60 | 200 / ODE | 4.07 s | `3.823 ± 0.033` | `esmfold2` | `2.296, 6.087, 2.004, 6.789` | 2.004 (`d3`) | 80.3 (64.9–80.3) |
| `80_ode` (`seed=42`) | 80 | 200 / ODE | 5.17 s | `3.821 ± 0.047` | `esmfold2` | `11.359, 11.644, 12.341, 13.586` | 11.359 (`d1`) | 35.6 (34.9–44.7) |

## CLI Usage

```bash
# Score with ProteinMPNN (Metal GPU)
zdesign score --model proteinmpnn --input protein.pdb --gpu --json

# Score with LigandMPNN (mmCIF + ligand filter) or external V2000 SDF
zdesign score --model ligandmpnn --input 1ilh.cif --ligand SRL --gpu --json
zdesign score --model ligandmpnn --input 1HVY_D16_protein.pdb --ligand-sdf 1HVY_D16_ligand_start_conf.sdf --gpu

# Design sequences with fixed active-site positions + pack all-atom sidechains
zdesign design --model ligandmpnn --input 1BC8.pdb --num-seqs 4 --temp 0.1 --seed 42 --gpu \
  --pack-sidechains --num-steps 2 -o designed_packed.pdb

# Standalone sidechain packing
zdesign pack --input 1HVY_D16_protein.pdb --ligand-sdf 1HVY_D16_ligand_start_conf.sdf \
  --num-steps 2 -o packed.pdb

# Score & design with ESM-IF1 (Metal GVP + Transformer)
zdesign score --model esm_if1 --input 5L33.pdb --chains A --gpu --json
zdesign design --model esm_if1 --input 5L33.pdb --chains A --num-seqs 2 --temp 0.1 --seed 42 --gpu

# De novo backbone generation with Proteina 60M notri (Metal GPU)
zdesign generate --length 60 --steps 400 --seed 7 --gpu -o gen60.pdb --json
```

## Honest Caveats & Limitations

- **Proteina 60M `notri` is Cα-only and unconditional:** Backbone atoms (`N, C, O`) are reconstructed using a local trans-peptide plane heuristic (`u_i × u_{i+1}`), not an all-atom denoiser (mean `O` error on `5L33.pdb` is `0.77 Å`, vs `N = 0.18 Å`, `C = 0.24 Å`). CATH fold conditioning is set to the null class embedding.
- **Proteina SDE vs ODE & small-sample `scRMSD` caveat:** The self-consistency table covers only 2 lengths and 1 seed per setting (`n=4` designs each). On `L=80`, 200-step ODE failed (`scRMSD = 11.4–13.6 Å`) while 400-step SDE succeeded (`1.95–2.53 Å`), consistent with Proteina's recommended `dt = 0.0025` SDE setting. Also note ProteinMPNN at `temp=0.1` produces Ala-enriched helical bundles (e.g. `60_sde400 d4`: `GSAEARARLAAAAALARAHYREKGERPTVAELAAREGLSKAQAREALERALAELAAEALA`, 13 unique AAs, ~35% Ala), which are easier for single-sequence refolders than diverse α/β folds.
- **LigandMPNN sidechain packer runs on CPU:** `zdesign pack` is already 2.19× faster than PyTorch CPU on `1BC8.pdb` (`115.80 ms` vs `253.99 ms`), and verifies single-step torsion logit parity with shared `--init-xyz14`; full multi-step sampling uses a wrapped-Gaussian von Mises mode approximation and is not bit-exact with PyTorch's RNG trajectory.
- **Autoregressive `design` decoding runs on CPU:** Scoring and Proteina generation execute on Metal; `design` runs single-token decoding steps on CPU (KV-cached for ESM-IF1, per-node message update for MPNN).
- **Unconditional (`--backbone-only`) scoring vs LigandMPNN `score(use_sequence=False)`:** `zdesign --backbone-only` matches `ProteinMPNN.unconditional_probs()` (all edges forward, `mask_fw = mask_1D`, `mask_bw = 0`), not `LigandMPNN.score(use_sequence=False)` which masks out backward neighbors using a random `decoding_order`.
- **Single-chain vs multi-chain ESM-IF1:** `zdesign` matches `facebookresearch/esm`'s standard single-chain `CoordBatchConverter` behavior (including its `+inf` padding quirk where `padding_mask` is `False` and `confidence` is `0.0` at the sentinel ends). Multi-chain gap-token insertion (`multichain_util.py`) is not yet implemented.
- **Python 3.15 oracle shims:** Official `esm.inverse_folding`, `LigandMPNN/openfold`, and `proteina/openfold` import legacy packages (`torch_geometric`, `biotite.structure.filter_backbone`, `tree`, `torch_scatter`, `np.int`/`np.float`). The `scripts/verify_*.py` scripts apply lightweight runtime shims so they run cleanly on current `uv` Python toolchains without modifying upstream repos.
