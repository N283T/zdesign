//! Pure-Zig LigandMPNN sidechain packer (`ligandmpnn_sc_v_32_002_16`).
//!
//! Implements the exact `Packer` architecture from `dauparas/LigandMPNN/sc_utils.py`:
//!   - Encoder: 32-kNN CA graph, 25x16 RBF (0..20 Å), ±32 relative pos, 21-d AA one-hot,
//!     plus nearest M=16 hetero ligand/metal/nucleotide context atoms (147-d periodic table
//!     one-hot, 5x16 RBF, 4 local-frame angles, 2x DecLayerJ + 2x DecLayer, V_C + V_C_norm).
//!   - Decoder: 14x14x16 sidechain RBF + 42-d AA pair one-hot (`3178 -> 128`),
//!     14xMx16 protein-ligand RBF + 120-d element one-hot (`136 -> 16 -> 3584 -> 128`),
//!     3 DecLayer blocks -> `W_torsions` (`[36, 128]`) predicting 4 chi angles × 3 von Mises
//!     mixture components `(mean, concentration = 0.1 + softplus(raw), mix_logits)`.
//!   - All-atom coordinate reconstruction: exact OpenFold/AF2 `make_transform_from_reference`,
//!     `torsion_angles_to_frames`, and `frames_and_literature_positions_to_atom14_pos`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const safetensors = @import("safetensors.zig");
const structure = @import("structure.zig");
const compute = @import("compute.zig");
const mpnn = @import("mpnn.zig");
const af2 = @import("af2_tables.zig");

const D = 128;
const NUM_RBF = 16;
const NUM_POS = 16;
const MAX_REL_FEAT = 32;
const POS_VOCAB = 66;
const NUM_MIX = 3;
const LN_EPS: f32 = 1e-5;
const MSG_SCALE_INV: f32 = 1.0 / 30.0;

// Periodic table group/period matching LigandMPNN sc_utils.py.
const pt_group = [119]u8{
    0,
    1,
    18,
    1,
    2,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
};

const pt_period = [119]u8{
    0,
    1,
    1,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    3,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    5,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    6,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
};

pub const Model = struct {
    allocator: Allocator,
    store: safetensors.Store,
    top_k: usize,
    atom_context_num: usize,
    num_enc: usize,
    num_dec: usize,
    num_ctx: usize,

    pos_emb: mpnn.LinearW,
    enc_edge_emb: mpnn.LinearW,
    enc_norm_edges: mpnn.NormW,
    enc_node_emb: mpnn.LinearW,
    enc_norm_nodes: mpnn.NormW,

    w_xy_proj: mpnn.LinearW,
    dec_edge_emb: mpnn.LinearW,
    dec_norm_edges: mpnn.NormW,
    dec_node_emb: mpnn.LinearW,
    dec_norm_nodes: mpnn.NormW,

    node_proj_down: mpnn.LinearW,
    norm_nodes: mpnn.NormW,
    type_linear: mpnn.LinearW,
    y_nodes_emb: mpnn.LinearW,
    y_edges_emb: mpnn.LinearW,
    norm_y_nodes: mpnn.NormW,
    norm_y_edges: mpnn.NormW,

    w_e: mpnn.LinearW,
    w_v: mpnn.LinearW,
    w_f: mpnn.LinearW,
    w_v_sc: mpnn.LinearW,
    linear_down: mpnn.LinearW,
    w_torsions: mpnn.LinearW,

    w_c: mpnn.LinearW,
    w_e_ctx: mpnn.LinearW,
    w_nodes_y: mpnn.LinearW,
    w_edges_y: mpnn.LinearW,
    v_c: mpnn.LinearW,
    v_c_norm: mpnn.NormW,

    enc_layers: []mpnn.EncLayerW,
    dec_layers: []mpnn.DecLayerW,
    ctx_layers: []mpnn.DecLayerW,
    y_ctx_layers: []mpnn.DecLayerW,

    fn loadLinear(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8, has_bias: bool) !mpnn.LinearW {
        const wn = try std.fmt.allocPrint(allocator, "{s}.weight", .{prefix});
        defer allocator.free(wn);
        const info = store.get(wn) orelse return error.MissingTensor;
        const w = try store.sliceF32(wn);
        var b: ?[]const f32 = null;
        if (has_bias) {
            const bn = try std.fmt.allocPrint(allocator, "{s}.bias", .{prefix});
            defer allocator.free(bn);
            b = try store.sliceF32(bn);
        }
        return .{ .w = w, .b = b, .out_dim = info.shape[0], .in_dim = info.shape[1] };
    }

    fn loadNorm(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8) !mpnn.NormW {
        const wn = try std.fmt.allocPrint(allocator, "{s}.weight", .{prefix});
        defer allocator.free(wn);
        const bn = try std.fmt.allocPrint(allocator, "{s}.bias", .{prefix});
        defer allocator.free(bn);
        return .{ .w = try store.sliceF32(wn), .b = try store.sliceF32(bn) };
    }

    fn loadEncLayer(store: *const safetensors.Store, allocator: Allocator, i: usize) !mpnn.EncLayerW {
        var pbuf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pbuf, "encoder_layers.{d}", .{i});
        var buf: [96]u8 = undefined;
        return .{
            .norm1 = try loadNorm(store, allocator, try std.fmt.bufPrint(&buf, "{s}.norm1", .{p})),
            .norm2 = try loadNorm(store, allocator, try std.fmt.bufPrint(&buf, "{s}.norm2", .{p})),
            .norm3 = try loadNorm(store, allocator, try std.fmt.bufPrint(&buf, "{s}.norm3", .{p})),
            .w1 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W1", .{p}), true),
            .w2 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W2", .{p}), true),
            .w3 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W3", .{p}), true),
            .w11 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W11", .{p}), true),
            .w12 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W12", .{p}), true),
            .w13 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W13", .{p}), true),
            .ff_in = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.dense.W_in", .{p}), true),
            .ff_out = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.dense.W_out", .{p}), true),
        };
    }

    fn loadDecLayer(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8, i: usize) !mpnn.DecLayerW {
        var pbuf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pbuf, "{s}.{d}", .{ prefix, i });
        var buf: [96]u8 = undefined;
        return .{
            .norm1 = try loadNorm(store, allocator, try std.fmt.bufPrint(&buf, "{s}.norm1", .{p})),
            .norm2 = try loadNorm(store, allocator, try std.fmt.bufPrint(&buf, "{s}.norm2", .{p})),
            .w1 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W1", .{p}), true),
            .w2 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W2", .{p}), true),
            .w3 = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.W3", .{p}), true),
            .ff_in = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.dense.W_in", .{p}), true),
            .ff_out = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.dense.W_out", .{p}), true),
        };
    }

    pub fn load(allocator: Allocator, path: []const u8) !Model {
        var store = try safetensors.Store.open(allocator, path);
        errdefer store.deinit();

        const top_k = store.getMetaInt("num_edges", 32);
        const atom_context_num = store.getMetaInt("atom_context_num", 16);
        const num_enc = store.getMetaInt("num_encoder_layers", 3);
        const num_dec = store.getMetaInt("num_decoder_layers", 3);
        const num_ctx = store.getMetaInt("num_context_layers", 2);

        const enc_layers = try allocator.alloc(mpnn.EncLayerW, num_enc);
        errdefer allocator.free(enc_layers);
        for (0..num_enc) |i| enc_layers[i] = try loadEncLayer(&store, allocator, i);

        const dec_layers = try allocator.alloc(mpnn.DecLayerW, num_dec);
        errdefer allocator.free(dec_layers);
        for (0..num_dec) |i| dec_layers[i] = try loadDecLayer(&store, allocator, "decoder_layers", i);

        const ctx_layers = try allocator.alloc(mpnn.DecLayerW, num_ctx);
        errdefer allocator.free(ctx_layers);
        for (0..num_ctx) |i| ctx_layers[i] = try loadDecLayer(&store, allocator, "context_encoder_layers", i);

        const y_ctx_layers = try allocator.alloc(mpnn.DecLayerW, num_ctx);
        errdefer allocator.free(y_ctx_layers);
        for (0..num_ctx) |i| y_ctx_layers[i] = try loadDecLayer(&store, allocator, "y_context_encoder_layers", i);

        return .{
            .allocator = allocator,
            .store = store,
            .top_k = top_k,
            .atom_context_num = atom_context_num,
            .num_enc = num_enc,
            .num_dec = num_dec,
            .num_ctx = num_ctx,
            .pos_emb = try loadLinear(&store, allocator, "features.positional_embeddings.linear", true),
            .enc_edge_emb = try loadLinear(&store, allocator, "features.enc_edge_embedding", false),
            .enc_norm_edges = try loadNorm(&store, allocator, "features.enc_norm_edges"),
            .enc_node_emb = try loadLinear(&store, allocator, "features.enc_node_embedding", false),
            .enc_norm_nodes = try loadNorm(&store, allocator, "features.enc_norm_nodes"),
            .w_xy_proj = try loadLinear(&store, allocator, "features.W_XY_project_down1", true),
            .dec_edge_emb = try loadLinear(&store, allocator, "features.dec_edge_embedding1", false),
            .dec_norm_edges = try loadNorm(&store, allocator, "features.dec_norm_edges1"),
            .dec_node_emb = try loadLinear(&store, allocator, "features.dec_node_embedding1", false),
            .dec_norm_nodes = try loadNorm(&store, allocator, "features.dec_norm_nodes1"),
            .node_proj_down = try loadLinear(&store, allocator, "features.node_project_down", true),
            .norm_nodes = try loadNorm(&store, allocator, "features.norm_nodes"),
            .type_linear = try loadLinear(&store, allocator, "features.type_linear", true),
            .y_nodes_emb = try loadLinear(&store, allocator, "features.y_nodes", false),
            .y_edges_emb = try loadLinear(&store, allocator, "features.y_edges", false),
            .norm_y_nodes = try loadNorm(&store, allocator, "features.norm_y_nodes"),
            .norm_y_edges = try loadNorm(&store, allocator, "features.norm_y_edges"),
            .w_e = try loadLinear(&store, allocator, "W_e", true),
            .w_v = try loadLinear(&store, allocator, "W_v", true),
            .w_f = try loadLinear(&store, allocator, "W_f", true),
            .w_v_sc = try loadLinear(&store, allocator, "W_v_sc", true),
            .linear_down = try loadLinear(&store, allocator, "linear_down", true),
            .w_torsions = try loadLinear(&store, allocator, "W_torsions", true),
            .w_c = try loadLinear(&store, allocator, "W_c", true),
            .w_e_ctx = try loadLinear(&store, allocator, "W_e_context", true),
            .w_nodes_y = try loadLinear(&store, allocator, "W_nodes_y", true),
            .w_edges_y = try loadLinear(&store, allocator, "W_edges_y", true),
            .v_c = try loadLinear(&store, allocator, "V_C", false),
            .v_c_norm = try loadNorm(&store, allocator, "V_C_norm"),
            .enc_layers = enc_layers,
            .dec_layers = dec_layers,
            .ctx_layers = ctx_layers,
            .y_ctx_layers = y_ctx_layers,
        };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.enc_layers);
        self.allocator.free(self.dec_layers);
        self.allocator.free(self.ctx_layers);
        self.allocator.free(self.y_ctx_layers);
        self.store.deinit();
        self.* = undefined;
    }
};

// ============================================================================
// Rigid-frame SE(3) Geometry (exact match to OpenFold `feats` + `Rigid`)
// ============================================================================

const Rigid = struct {
    r: [3][3]f32, // rows of 3x3 rotation matrix
    t: [3]f32,

    fn mulMat(a: [3][3]f32, b: [3][3]f32) [3][3]f32 {
        var out: [3][3]f32 = undefined;
        inline for (0..3) |i| {
            inline for (0..3) |j| {
                out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        return out;
    }

    fn apply(self: Rigid, v: [3]f32) [3]f32 {
        return .{
            self.r[0][0] * v[0] + self.r[0][1] * v[1] + self.r[0][2] * v[2] + self.t[0],
            self.r[1][0] * v[0] + self.r[1][1] * v[1] + self.r[1][2] * v[2] + self.t[1],
            self.r[2][0] * v[0] + self.r[2][1] * v[1] + self.r[2][2] * v[2] + self.t[2],
        };
    }

    fn compose(self: Rigid, other: Rigid) Rigid {
        return .{
            .r = mulMat(self.r, other.r),
            .t = self.apply(other.t),
        };
    }

    fn from4x4(m: [4][4]f32) Rigid {
        return .{
            .r = .{
                .{ m[0][0], m[0][1], m[0][2] },
                .{ m[1][0], m[1][1], m[1][2] },
                .{ m[2][0], m[2][1], m[2][2] },
            },
            .t = .{ m[0][3], m[1][3], m[2][3] },
        };
    }
};

/// Exact match to OpenFold `Rigid.make_transform_from_reference(n, ca, c, eps=1e-9)`.
pub fn makeBackboneRigid(n_xyz: [3]f32, ca_xyz: [3]f32, c_xyz: [3]f32) Rigid {
    const v1 = compute.vec3Sub(c_xyz, ca_xyz);
    const v2 = compute.vec3Sub(n_xyz, ca_xyz);
    const e1_len = @sqrt(compute.vec3Dot(v1, v1) + 1e-9);
    const e1: [3]f32 = .{ v1[0] / e1_len, v1[1] / e1_len, v1[2] / e1_len };
    const dot = compute.vec3Dot(e1, v2);
    const u2v: [3]f32 = .{ v2[0] - e1[0] * dot, v2[1] - e1[1] * dot, v2[2] - e1[2] * dot };
    const e2_len = @sqrt(compute.vec3Dot(u2v, u2v) + 1e-9);
    const e2: [3]f32 = .{ u2v[0] / e2_len, u2v[1] / e2_len, u2v[2] / e2_len };
    const e3 = compute.vec3Cross(e1, e2);
    return .{
        .r = .{
            .{ e1[0], e2[0], e3[0] },
            .{ e1[1], e2[1], e3[1] },
            .{ e1[2], e2[2], e3[2] },
        },
        .t = ca_xyz,
    };
}

/// Build all 14 heavy atom coordinates from backbone rigid + AF2 torsion sin/cos `[7][2]`.
/// `chis_sc`: `[4][2]` `(sin, cos)` for chi1..chi4.
pub fn reconstructAtom14(
    bb_rigid: Rigid,
    aa_af2: u8,
    chis_sc: [4][2]f32,
    out_xyz: *[14][3]f32,
    out_mask: *[14]f32,
) void {
    // 8 rigid group frames (0=bb, 1=omega, 2=phi, 3=psi, 4=chi1, 5=chi2, 6=chi3, 7=chi4)
    var frames: [8]Rigid = undefined;
    frames[0] = bb_rigid;
    // omega/phi/psi default to identity rotations for O/CB placement except psi for O (we overwrite N/CA/C/O from input anyway).
    const id_sc = [2]f32{ 0.0, 1.0 };
    const sin_cos: [7][2]f32 = .{ id_sc, id_sc, id_sc, chis_sc[0], chis_sc[1], chis_sc[2], chis_sc[3] };
    inline for (0..7) |k| {
        const s = sin_cos[k][0];
        const c = sin_cos[k][1];
        const rot: Rigid = .{
            .r = .{
                .{ 1, 0, 0 },
                .{ 0, c, -s },
                .{ 0, s, c },
            },
            .t = .{ 0, 0, 0 },
        };
        const def_f = Rigid.from4x4(af2.rigid_group_default_frame[aa_af2][k + 1]);
        const local = def_f.compose(rot);
        const parent: usize = if (k < 4) 0 else k; // 4->0, 5->4, 6->5, 7->6
        frames[k + 1] = frames[parent].compose(local);
    }
    inline for (0..14) |a| {
        const m = af2.atom14_mask[aa_af2][a];
        out_mask[a] = m;
        if (m > 0.5) {
            const g = af2.atom14_to_rigid_group[aa_af2][a];
            out_xyz[a] = frames[g].apply(af2.atom14_rigid_group_positions[aa_af2][a]);
        } else {
            out_xyz[a] = .{ 0, 0, 0 };
        }
    }
}

pub const PackResult = struct {
    allocator: Allocator,
    L: usize,
    xyz14: [][14][3]f32,
    mask14: [][14]f32,
    mean: []f32, // [L, 4, 3]
    concentration: []f32, // [L, 4, 3]
    mix_logits: []f32, // [L, 4, 3]
    chi_angles: [][4]f32, // [L, 4]
    seq_mpnn: []u8,

    pub fn deinit(self: *PackResult) void {
        self.allocator.free(self.xyz14);
        self.allocator.free(self.mask14);
        self.allocator.free(self.mean);
        self.allocator.free(self.concentration);
        self.allocator.free(self.mix_logits);
        self.allocator.free(self.chi_angles);
        self.allocator.free(self.seq_mpnn);
        self.* = undefined;
    }
};

fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

/// Deterministic von Mises mixture mode estimate (picks highest-weight component's mean angle
/// when `deterministic` is true, or samples `num_samples` candidates around mixture components).
fn pickChiAngle(mean: [3]f32, conc: [3]f32, logits: [3]f32, rng: *compute.Rng, num_samples: usize) f32 {
    var probs: [3]f32 = undefined;
    compute.softmaxRow(&logits, &probs);
    var best_angle: f32 = mean[0];
    var best_score: f32 = -std.math.inf(f32);
    const n_samp = @max(@as(usize, 1), num_samples);
    for (0..n_samp) |_| {
        const comp = rng.sampleCategorical(&probs);
        const mu = mean[comp];
        const kappa = conc[comp];
        // Best-of-N around von Mises mode (exact approximation using wrapped Gaussian for kappa > 1).
        const u_1 = @max(rng.nextF32(), 1e-7);
        const u_2 = rng.nextF32();
        const z = @sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2);
        const sigma: f32 = if (kappa > 0.25) 1.0 / @sqrt(kappa) else 1.5;
        const cand = if (n_samp == 1) mu else mu + z * sigma * 0.5;
        var lp: f32 = 0.0;
        for (0..3) |c| {
            // Unnormalized von Mises log-density approximation (omits constant log I0 ratio minor term via -kappa).
            lp += probs[c] * @exp(conc[c] * (@cos(cand - mean[c]) - 1.0));
        }
        if (lp > best_score) {
            best_score = lp;
            best_angle = cand;
        }
    }
    return best_angle;
}

const DistIdx = struct { d: f32, idx: u32 };

fn runEncLayer(allocator: Allocator, l: mpnn.EncLayerW, h_V: []f32, h_E: []f32, E_idx: []const u32, mask_v: []const f32, mask_attend: []const f32, L: usize, K: usize) !void {
    const lk = L * K;
    const h_ev = try allocator.alloc(f32, lk * 3 * D);
    defer allocator.free(h_ev);
    const tmp1 = try allocator.alloc(f32, lk * D);
    defer allocator.free(tmp1);
    const tmp2 = try allocator.alloc(f32, lk * D);
    defer allocator.free(tmp2);
    const dh = try allocator.alloc(f32, L * D);
    defer allocator.free(dh);
    const ff_mid = try allocator.alloc(f32, L * 4 * D);
    defer allocator.free(ff_mid);

    for (0..L) |i| {
        for (0..K) |k| {
            const j: usize = E_idx[i * K + k];
            const dst = h_ev[(i * K + k) * 3 * D ..][0 .. 3 * D];
            @memcpy(dst[0..D], h_V[i * D ..][0..D]);
            @memcpy(dst[D .. 2 * D], h_E[(i * K + k) * D ..][0..D]);
            @memcpy(dst[2 * D .. 3 * D], h_V[j * D ..][0..D]);
        }
    }
    compute.linearGelu(h_ev, l.w1.w, l.w1.b, tmp1, lk, D, 3 * D);
    compute.linearGelu(tmp1, l.w2.w, l.w2.b, tmp2, lk, D, D);
    compute.linear(tmp2, l.w3.w, l.w3.b, tmp1, lk, D, D, false);
    for (0..L) |i| {
        const out = dh[i * D ..][0..D];
        @memcpy(out, h_V[i * D ..][0..D]);
        for (0..D) |d| {
            var acc: f32 = 0.0;
            for (0..K) |k| acc += mask_attend[i * K + k] * tmp1[(i * K + k) * D + d];
            out[d] += acc * MSG_SCALE_INV;
        }
    }
    compute.layerNorm(dh, l.norm1.w, l.norm1.b, h_V, L, D, LN_EPS);
    compute.linearGelu(h_V, l.ff_in.w, l.ff_in.b, ff_mid, L, 4 * D, D);
    compute.linear(ff_mid, l.ff_out.w, l.ff_out.b, dh, L, D, 4 * D, false);
    for (0..L * D) |x| dh[x] += h_V[x];
    compute.layerNorm(dh, l.norm2.w, l.norm2.b, h_V, L, D, LN_EPS);
    for (0..L) |i| {
        if (mask_v[i] == 0.0) @memset(h_V[i * D ..][0..D], 0.0);
    }

    for (0..L) |i| {
        for (0..K) |k| {
            const j: usize = E_idx[i * K + k];
            const dst = h_ev[(i * K + k) * 3 * D ..][0 .. 3 * D];
            @memcpy(dst[0..D], h_V[i * D ..][0..D]);
            @memcpy(dst[D .. 2 * D], h_E[(i * K + k) * D ..][0..D]);
            @memcpy(dst[2 * D .. 3 * D], h_V[j * D ..][0..D]);
        }
    }
    compute.linearGelu(h_ev, l.w11.w, l.w11.b, tmp1, lk, D, 3 * D);
    compute.linearGelu(tmp1, l.w12.w, l.w12.b, tmp2, lk, D, D);
    compute.linear(tmp2, l.w13.w, l.w13.b, tmp1, lk, D, D, false);
    for (0..lk * D) |x| tmp1[x] += h_E[x];
    compute.layerNorm(tmp1, l.norm3.w, l.norm3.b, h_E, lk, D, LN_EPS);
}

fn runDecLayer(allocator: Allocator, l: mpnn.DecLayerW, h_V: []f32, h_E_cat: []const f32, mask_v: []const f32, mask_attend: ?[]const f32, rows: usize, K: usize, in_e: usize) !void {
    const rk = rows * K;
    const w_in = D + in_e;
    const h_ev = try allocator.alloc(f32, rk * w_in);
    defer allocator.free(h_ev);
    const tmp1 = try allocator.alloc(f32, rk * D);
    defer allocator.free(tmp1);
    const tmp2 = try allocator.alloc(f32, rk * D);
    defer allocator.free(tmp2);
    const dh = try allocator.alloc(f32, rows * D);
    defer allocator.free(dh);
    const ff_mid = try allocator.alloc(f32, rows * 4 * D);
    defer allocator.free(ff_mid);

    for (0..rows) |i| {
        for (0..K) |k| {
            const dst = h_ev[(i * K + k) * w_in ..][0..w_in];
            @memcpy(dst[0..D], h_V[i * D ..][0..D]);
            @memcpy(dst[D..w_in], h_E_cat[(i * K + k) * in_e ..][0..in_e]);
        }
    }
    compute.linearGelu(h_ev, l.w1.w, l.w1.b, tmp1, rk, D, w_in);
    compute.linearGelu(tmp1, l.w2.w, l.w2.b, tmp2, rk, D, D);
    compute.linear(tmp2, l.w3.w, l.w3.b, tmp1, rk, D, D, false);
    for (0..rows) |i| {
        const out = dh[i * D ..][0..D];
        @memcpy(out, h_V[i * D ..][0..D]);
        for (0..D) |d| {
            var acc: f32 = 0.0;
            if (mask_attend) |ma| {
                for (0..K) |k| acc += ma[i * K + k] * tmp1[(i * K + k) * D + d];
            } else {
                for (0..K) |k| acc += tmp1[(i * K + k) * D + d];
            }
            out[d] += acc * MSG_SCALE_INV;
        }
    }
    compute.layerNorm(dh, l.norm1.w, l.norm1.b, h_V, rows, D, LN_EPS);
    compute.linearGelu(h_V, l.ff_in.w, l.ff_in.b, ff_mid, rows, 4 * D, D);
    compute.linear(ff_mid, l.ff_out.w, l.ff_out.b, dh, rows, D, 4 * D, false);
    for (0..rows * D) |x| dh[x] += h_V[x];
    compute.layerNorm(dh, l.norm2.w, l.norm2.b, h_V, rows, D, LN_EPS);
    for (0..rows) |i| {
        if (mask_v[i] == 0.0) @memset(h_V[i * D ..][0..D], 0.0);
    }
}

/// Pack sidechains for `st` (optionally overriding the sequence with `seq_override_mpnn`).
/// If `init_xyz14` is non-null, it is used directly as the initial atom14 coordinates (enables exact
/// single-step oracle parity vs PyTorch with shared initial noised coordinates!).
pub fn pack(
    allocator: Allocator,
    m: *const Model,
    st: *const structure.Structure,
    seq_override_mpnn: ?[]const u8,
    num_steps: usize,
    num_samples: usize,
    seed: u64,
    init_xyz14: ?[]const [14][3]f32,
) !PackResult {
    const L = st.residues.len;
    const K = @min(m.top_k, L);
    const M = m.atom_context_num;

    const S = try allocator.alloc(u8, L);
    errdefer allocator.free(S);
    const mask = try allocator.alloc(f32, L);
    defer allocator.free(mask);
    const N = try allocator.alloc([3]f32, L);
    defer allocator.free(N);
    const CA = try allocator.alloc([3]f32, L);
    defer allocator.free(CA);
    const C = try allocator.alloc([3]f32, L);
    defer allocator.free(C);
    const O = try allocator.alloc([3]f32, L);
    defer allocator.free(O);
    const CB = try allocator.alloc([3]f32, L);
    defer allocator.free(CB);
    const rigids = try allocator.alloc(Rigid, L);
    defer allocator.free(rigids);

    const orig_CB = try allocator.alloc([3]f32, L);
    defer allocator.free(orig_CB);
    for (st.residues, 0..) |r, i| {
        const ok = r.hasAllBackbone();
        mask[i] = if (ok) 1.0 else 0.0;
        orig_CB[i] = if (ok) compute.virtualCb(r.n, r.ca, r.c) else .{ 0, 0, 0 };
        if (ok and init_xyz14 != null) {
            const ix = init_xyz14.?[i];
            N[i] = ix[0];
            CA[i] = ix[1];
            C[i] = ix[2];
            O[i] = ix[3];
        } else {
            N[i] = if (ok) r.n else .{ 0, 0, 0 };
            CA[i] = if (ok) r.ca else .{ 0, 0, 0 };
            C[i] = if (ok) r.c else .{ 0, 0, 0 };
            O[i] = if (ok) r.o else .{ 0, 0, 0 };
        }
        CB[i] = if (ok) compute.virtualCb(N[i], CA[i], C[i]) else .{ 0, 0, 0 };
        rigids[i] = makeBackboneRigid(N[i], CA[i], C[i]);
        S[i] = if (seq_override_mpnn) |ov| ov[i] else r.aa_idx;
    }

    // R_idx matching LigandMPNN `featurize()`
    const r_idx = try allocator.alloc(i32, L);
    defer allocator.free(r_idx);
    var count: i32 = 0;
    var prev: i32 = -100000;
    for (st.residues, 0..) |res, i| {
        if (prev == res.resseq) count += 1;
        r_idx[i] = res.resseq + count;
        prev = res.resseq;
    }

    // k-NN CA graph
    const E_idx = try allocator.alloc(u32, L * K);
    defer allocator.free(E_idx);
    const D_row = try allocator.alloc(f32, L);
    defer allocator.free(D_row);
    const pairs = try allocator.alloc(DistIdx, L);
    defer allocator.free(pairs);
    for (0..L) |i| {
        var d_max: f32 = 0.0;
        for (0..L) |j| {
            const d = mask[i] * mask[j] * compute.vec3DistEps(CA[i], CA[j], 1e-6);
            D_row[j] = d;
            if (d > d_max) d_max = d;
        }
        for (0..L) |j| {
            pairs[j] = .{ .d = D_row[j] + (1.0 - mask[i] * mask[j]) * d_max, .idx = @intCast(j) };
        }
        std.sort.pdq(DistIdx, pairs, {}, struct {
            fn lt(_: void, a: DistIdx, b: DistIdx) bool {
                if (a.d != b.d) return a.d < b.d;
                return a.idx < b.idx;
            }
        }.lt);
        for (0..K) |k| E_idx[i * K + k] = pairs[k].idx;
    }

    const mask_attend_enc = try allocator.alloc(f32, L * K);
    defer allocator.free(mask_attend_enc);
    for (0..L) |i| {
        for (0..K) |k| mask_attend_enc[i * K + k] = mask[i] * mask[E_idx[i * K + k]];
    }

    // Encoder edge features: Note LOWER=0.0, UPPER=20.0 and order [N,CA,C,O,CB] x [N,CA,C,O,CB]!
    const edge_in = NUM_POS + 25 * NUM_RBF;
    const raw_e = try allocator.alloc(f32, L * K * edge_in);
    defer allocator.free(raw_e);
    for (0..L) |i| {
        for (0..K) |k| {
            const j: usize = E_idx[i * K + k];
            const dst = raw_e[(i * K + k) * edge_in ..][0..edge_in];
            const same_chain = (st.residues[i].chain_idx == st.residues[j].chain_idx);
            const bucket: usize = if (same_chain)
                @intCast(std.math.clamp(r_idx[i] - r_idx[j] + MAX_REL_FEAT, 0, 2 * MAX_REL_FEAT))
            else
                2 * MAX_REL_FEAT + 1;
            const pb = m.pos_emb.b.?;
            for (0..NUM_POS) |p_i| dst[p_i] = m.pos_emb.w[p_i * POS_VOCAB + bucket] + pb[p_i];

            const ai_arr = [5][3]f32{ N[i], CA[i], C[i], O[i], CB[i] };
            const aj_arr = [5][3]f32{ N[j], CA[j], C[j], O[j], CB[j] };
            inline for (0..5) |p1| {
                inline for (0..5) |p2| {
                    const d = compute.vec3DistEps(ai_arr[p1], aj_arr[p2], 1e-6);
                    compute.rbf16(d, 0.0, 20.0, dst[NUM_POS + (p1 * 5 + p2) * NUM_RBF ..][0..NUM_RBF]);
                }
            }
        }
    }
    const E_feat = try allocator.alloc(f32, L * K * D);
    defer allocator.free(E_feat);
    compute.linear(raw_e, m.enc_edge_emb.w, null, E_feat, L * K, D, edge_in, false);
    compute.layerNorm(E_feat, m.enc_norm_edges.w, m.enc_norm_edges.b, E_feat, L * K, D, LN_EPS);

    // Encoder node features: one-hot S (21) -> enc_node_embedding -> enc_norm_nodes
    const s_oh = try allocator.alloc(f32, L * 21);
    defer allocator.free(s_oh);
    @memset(s_oh, 0.0);
    for (0..L) |i| s_oh[i * 21 + S[i]] = 1.0;
    const V_feat = try allocator.alloc(f32, L * D);
    defer allocator.free(V_feat);
    compute.linear(s_oh, m.enc_node_emb.w, null, V_feat, L, D, 21, false);
    compute.layerNorm(V_feat, m.enc_norm_nodes.w, m.enc_norm_nodes.b, V_feat, L, D, LN_EPS);

    // Nearest M=16 ligand/hetero context atoms
    const Y = try allocator.alloc([3]f32, L * M);
    defer allocator.free(Y);
    const Y_t = try allocator.alloc(u8, L * M);
    defer allocator.free(Y_t);
    const Y_m = try allocator.alloc(f32, L * M);
    defer allocator.free(Y_m);
    @memset(Y, .{ 0, 0, 0 });
    @memset(Y_t, 0);
    @memset(Y_m, 0.0);
    if (st.context_atoms.len > 0) {
        const cpairs = try allocator.alloc(DistIdx, st.context_atoms.len);
        defer allocator.free(cpairs);
        const take = @min(M, st.context_atoms.len);
        for (0..L) |i| {
            for (st.context_atoms, 0..) |ca, a| {
                const dx = orig_CB[i][0] - ca.pos[0];
                const dy = orig_CB[i][1] - ca.pos[1];
                const dz = orig_CB[i][2] - ca.pos[2];
                const l2 = dx * dx + dy * dy + dz * dz;
                cpairs[a] = .{ .d = l2 * mask[i] + (1.0 - mask[i]) * 1000.0, .idx = @intCast(a) };
            }
            std.sort.pdq(DistIdx, cpairs, {}, struct {
                fn lt(_: void, a: DistIdx, b: DistIdx) bool {
                    if (a.d != b.d) return a.d < b.d;
                    return a.idx < b.idx;
                }
            }.lt);
            for (0..take) |slot| {
                const a = cpairs[slot].idx;
                Y[i * M + slot] = st.context_atoms[a].pos;
                Y_t[i * M + slot] = st.context_atoms[a].element;
                Y_m[i * M + slot] = 1.0;
            }
        }
    }

    // Context features (LOWER=0.0, UPPER=20.0)
    const raw_ctx = try allocator.alloc(f32, L * M * 148);
    defer allocator.free(raw_ctx);
    const raw_yt = try allocator.alloc(f32, L * M * 147);
    defer allocator.free(raw_yt);
    @memset(raw_yt, 0.0);
    const tl_w = m.type_linear.w;
    const tl_b = m.type_linear.b.?;
    for (0..L) |i| {
        const v1 = compute.vec3Sub(N[i], CA[i]);
        const v2 = compute.vec3Sub(C[i], CA[i]);
        const v1n = @max(@sqrt(compute.vec3Dot(v1, v1)), 1e-12);
        const e1: [3]f32 = .{ v1[0] / v1n, v1[1] / v1n, v1[2] / v1n };
        const d12 = compute.vec3Dot(e1, v2);
        const u_2: [3]f32 = .{ v2[0] - e1[0] * d12, v2[1] - e1[1] * d12, v2[2] - e1[2] * d12 };
        const u2n = @max(@sqrt(compute.vec3Dot(u_2, u_2)), 1e-12);
        const e2: [3]f32 = .{ u_2[0] / u2n, u_2[1] / u2n, u_2[2] / u2n };
        const e3 = compute.vec3Cross(e1, e2);

        for (0..M) |slot| {
            const im = i * M + slot;
            const yp = Y[im];
            const z: usize = if (Y_t[im] <= 118) Y_t[im] else 0;
            const g: usize = pt_group[z];
            const p: usize = pt_period[z];
            raw_yt[im * 147 + z] = 1.0;
            raw_yt[im * 147 + 120 + g] = 1.0;
            raw_yt[im * 147 + 139 + p] = 1.0;
            const dst = raw_ctx[im * 148 ..][0..148];
            compute.rbf16(compute.vec3DistEps(N[i], yp, 1e-6), 0.0, 20.0, dst[0..16]);
            compute.rbf16(compute.vec3DistEps(CA[i], yp, 1e-6), 0.0, 20.0, dst[16..32]);
            compute.rbf16(compute.vec3DistEps(C[i], yp, 1e-6), 0.0, 20.0, dst[32..48]);
            compute.rbf16(compute.vec3DistEps(O[i], yp, 1e-6), 0.0, 20.0, dst[48..64]);
            compute.rbf16(compute.vec3DistEps(CB[i], yp, 1e-6), 0.0, 20.0, dst[64..80]);
            for (0..64) |o| {
                const rw = tl_w[o * 147 ..][0..147];
                dst[80 + o] = rw[z] + rw[120 + g] + rw[139 + p] + tl_b[o];
            }
            const diff = compute.vec3Sub(yp, CA[i]);
            const lv0 = compute.vec3Dot(e1, diff);
            const lv1 = compute.vec3Dot(e2, diff);
            const lv2 = compute.vec3Dot(e3, diff);
            const rxy = @sqrt(lv0 * lv0 + lv1 * lv1 + 1e-8);
            const rxyz = @sqrt(lv0 * lv0 + lv1 * lv1 + lv2 * lv2) + 1e-8;
            dst[144] = lv0 / rxy;
            dst[145] = lv1 / rxy;
            dst[146] = rxy / rxyz;
            dst[147] = lv2 / rxyz;
        }
    }
    const E_ctx_feat = try allocator.alloc(f32, L * M * D);
    defer allocator.free(E_ctx_feat);
    compute.linear(raw_ctx, m.node_proj_down.w, m.node_proj_down.b, E_ctx_feat, L * M, D, 148, false);
    compute.layerNorm(E_ctx_feat, m.norm_nodes.w, m.norm_nodes.b, E_ctx_feat, L * M, D, LN_EPS);

    const Y_nodes_feat = try allocator.alloc(f32, L * M * D);
    defer allocator.free(Y_nodes_feat);
    compute.linear(raw_yt, m.y_nodes_emb.w, null, Y_nodes_feat, L * M, D, 147, false);
    compute.layerNorm(Y_nodes_feat, m.norm_y_nodes.w, m.norm_y_nodes.b, Y_nodes_feat, L * M, D, LN_EPS);

    const raw_ye = try allocator.alloc(f32, L * M * M * NUM_RBF);
    defer allocator.free(raw_ye);
    for (0..L) |i| {
        for (0..M) |a| {
            for (0..M) |b| {
                const d = compute.vec3DistEps(Y[i * M + a], Y[i * M + b], 1e-6);
                compute.rbf16(d, 0.0, 20.0, raw_ye[((i * M + a) * M + b) * NUM_RBF ..][0..NUM_RBF]);
            }
        }
    }
    const Y_edges_feat = try allocator.alloc(f32, L * M * M * D);
    defer allocator.free(Y_edges_feat);
    compute.linear(raw_ye, m.y_edges_emb.w, null, Y_edges_feat, L * M * M, D, NUM_RBF, false);
    compute.layerNorm(Y_edges_feat, m.norm_y_edges.w, m.norm_y_edges.b, Y_edges_feat, L * M * M, D, LN_EPS);

    // Run Encoder + Context Encoder
    const h_V = try allocator.alloc(f32, L * D);
    defer allocator.free(h_V);
    const h_E = try allocator.alloc(f32, L * K * D);
    defer allocator.free(h_E);
    compute.linear(V_feat, m.w_v.w, m.w_v.b, h_V, L, D, D, false);
    compute.linear(E_feat, m.w_e.w, m.w_e.b, h_E, L * K, D, D, false);
    for (m.enc_layers) |l| try runEncLayer(allocator, l, h_V, h_E, E_idx, mask, mask_attend_enc, L, K);

    const h_E_ctx = try allocator.alloc(f32, L * M * D);
    defer allocator.free(h_E_ctx);
    compute.linear(E_ctx_feat, m.w_e_ctx.w, m.w_e_ctx.b, h_E_ctx, L * M, D, D, false);
    const h_V_C = try allocator.alloc(f32, L * D);
    defer allocator.free(h_V_C);
    compute.linear(h_V, m.w_c.w, m.w_c.b, h_V_C, L, D, D, false);
    const y_nodes = try allocator.alloc(f32, L * M * D);
    defer allocator.free(y_nodes);
    compute.linear(Y_nodes_feat, m.w_nodes_y.w, m.w_nodes_y.b, y_nodes, L * M, D, D, false);
    const y_edges = try allocator.alloc(f32, L * M * M * D);
    defer allocator.free(y_edges);
    compute.linear(Y_edges_feat, m.w_edges_y.w, m.w_edges_y.b, y_edges, L * M * M, D, D, false);
    const y_m_edges = try allocator.alloc(f32, L * M * M);
    defer allocator.free(y_m_edges);
    for (0..L) |i| {
        for (0..M) |a| {
            for (0..M) |b| y_m_edges[(i * M + a) * M + b] = Y_m[i * M + a] * Y_m[i * M + b];
        }
    }
    const ctx_cat = try allocator.alloc(f32, L * M * 2 * D);
    defer allocator.free(ctx_cat);
    for (0..m.num_ctx) |ci| {
        try runDecLayer(allocator, m.y_ctx_layers[ci], y_nodes, y_edges, Y_m, y_m_edges, L * M, M, D);
        for (0..L * M) |im| {
            @memcpy(ctx_cat[im * 2 * D ..][0..D], h_E_ctx[im * D ..][0..D]);
            @memcpy(ctx_cat[im * 2 * D + D ..][0..D], y_nodes[im * D ..][0..D]);
        }
        try runDecLayer(allocator, m.ctx_layers[ci], h_V_C, ctx_cat, mask, Y_m, L, M, 2 * D);
    }
    const vc_proj = try allocator.alloc(f32, L * D);
    defer allocator.free(vc_proj);
    compute.linear(h_V_C, m.v_c.w, null, vc_proj, L, D, D, false);
    compute.layerNorm(vc_proj, m.v_c_norm.w, m.v_c_norm.b, vc_proj, L, D, LN_EPS);
    for (0..L * D) |x| h_V[x] += vc_proj[x];

    // Initialize atom14 coordinates
    const xyz14 = try allocator.alloc([14][3]f32, L);
    errdefer allocator.free(xyz14);
    const mask14 = try allocator.alloc([14]f32, L);
    errdefer allocator.free(mask14);
    const chi_angles = try allocator.alloc([4]f32, L);
    errdefer allocator.free(chi_angles);
    @memset(chi_angles, .{ 0, 0, 0, 0 });

    var rng = compute.Rng.init(seed);
    for (0..L) |i| {
        const aa_af2 = af2.mpnn_to_af2[S[i]];
        var rand_chis: [4][2]f32 = undefined;
        for (0..4) |c| {
            const ang = 2.0 * std.math.pi * rng.nextF32();
            rand_chis[c] = .{ @sin(ang), @cos(ang) };
            chi_angles[i][c] = ang;
        }
        reconstructAtom14(rigids[i], aa_af2, rand_chis, &xyz14[i], &mask14[i]);
        if (init_xyz14) |ix| xyz14[i] = ix[i];
        if (mask[i] < 0.5) {
            @memset(&mask14[i], 0.0);
            for (0..14) |a| xyz14[i][a] = .{ 0, 0, 0 };
        }
    }

    // Iterative denoising decoder
    const raw_xy = try allocator.alloc(f32, L * 14 * M * 136);
    defer allocator.free(raw_xy);
    const xy_proj = try allocator.alloc(f32, L * 14 * M * 16);
    defer allocator.free(xy_proj);
    const v_sc_in = try allocator.alloc(f32, L * D);
    defer allocator.free(v_sc_in);
    const h_v_sc = try allocator.alloc(f32, L * D);
    defer allocator.free(h_v_sc);
    const h_v_cat = try allocator.alloc(f32, L * 2 * D);
    defer allocator.free(h_v_cat);
    const h_v_dec = try allocator.alloc(f32, L * D);
    defer allocator.free(h_v_dec);

    const dec_e_in = 14 * 14 * NUM_RBF + 42; // 3178
    const raw_f = try allocator.alloc(f32, L * K * dec_e_in);
    defer allocator.free(raw_f);
    const f_feat = try allocator.alloc(f32, L * K * D);
    defer allocator.free(f_feat);
    const h_f = try allocator.alloc(f32, L * K * D);
    defer allocator.free(h_f);
    const h_ef = try allocator.alloc(f32, L * K * 2 * D);
    defer allocator.free(h_ef);
    const tors_raw = try allocator.alloc(f32, L * 36);
    defer allocator.free(tors_raw);

    const mean = try allocator.alloc(f32, L * 4 * NUM_MIX);
    errdefer allocator.free(mean);
    const conc = try allocator.alloc(f32, L * 4 * NUM_MIX);
    errdefer allocator.free(conc);
    const mix_logits = try allocator.alloc(f32, L * 4 * NUM_MIX);
    errdefer allocator.free(mix_logits);

    for (0..@max(@as(usize, 1), num_steps)) |_| {
        // 1. Protein-ligand decoder node features
        for (0..L) |i| {
            for (0..14) |a| {
                const xm_ia = mask14[i][a];
                const xa = xyz14[i][a];
                for (0..M) |slot| {
                    const im = i * M + slot;
                    const row = raw_xy[((i * 14 + a) * M + slot) * 136 ..][0..136];
                    @memset(row, 0.0);
                    const gate = xm_ia * Y_m[im];
                    if (gate > 0.0) {
                        const d = compute.vec3DistEps(xa, Y[im], 1e-6);
                        compute.rbf16(d, 0.0, 20.0, row[0..16]);
                    }
                    const z: usize = if (Y_t[im] <= 118) Y_t[im] else 0;
                    row[16 + z] = 1.0;
                }
            }
        }
        compute.linear(raw_xy, m.w_xy_proj.w, m.w_xy_proj.b, xy_proj, L * 14 * M, 16, 136, false);
        compute.linear(xy_proj, m.dec_node_emb.w, null, v_sc_in, L, D, 14 * M * 16, false);
        compute.layerNorm(v_sc_in, m.dec_norm_nodes.w, m.dec_norm_nodes.b, v_sc_in, L, D, LN_EPS);

        // 2. Sidechain-sidechain decoder edge features (3178-d)
        for (0..L) |i| {
            const si: usize = S[i];
            for (0..K) |k| {
                const j: usize = E_idx[i * K + k];
                const sj: usize = S[j];
                const dst = raw_f[(i * K + k) * dec_e_in ..][0..dec_e_in];
                for (0..14) |a| {
                    const ma = mask14[i][a];
                    const pa = xyz14[i][a];
                    for (0..14) |b| {
                        const mb = mask14[j][b];
                        const rbf_dst = dst[(a * 14 + b) * NUM_RBF ..][0..NUM_RBF];
                        if (ma > 0.5 and mb > 0.5) {
                            const d = compute.vec3DistEps(pa, xyz14[j][b], 1e-6);
                            compute.rbf16(d, 0.0, 20.0, rbf_dst);
                        } else {
                            @memset(rbf_dst, 0.0);
                        }
                    }
                }
                const s_dst = dst[14 * 14 * NUM_RBF ..][0..42];
                @memset(s_dst, 0.0);
                s_dst[si] = 1.0;
                s_dst[21 + sj] = 1.0;
            }
        }
        compute.linear(raw_f, m.dec_edge_emb.w, null, f_feat, L * K, D, dec_e_in, false);
        compute.layerNorm(f_feat, m.dec_norm_edges.w, m.dec_norm_edges.b, f_feat, L * K, D, LN_EPS);

        compute.linear(f_feat, m.w_f.w, m.w_f.b, h_f, L * K, D, D, false);
        for (0..L * K) |ik| {
            @memcpy(h_ef[ik * 2 * D ..][0..D], h_E[ik * D ..][0..D]);
            @memcpy(h_ef[ik * 2 * D + D ..][0..D], h_f[ik * D ..][0..D]);
        }

        compute.linear(v_sc_in, m.w_v_sc.w, m.w_v_sc.b, h_v_sc, L, D, D, false);
        for (0..L) |i| {
            @memcpy(h_v_cat[i * 2 * D ..][0..D], h_V[i * D ..][0..D]);
            @memcpy(h_v_cat[i * 2 * D + D ..][0..D], h_v_sc[i * D ..][0..D]);
        }
        compute.linear(h_v_cat, m.linear_down.w, m.linear_down.b, h_v_dec, L, D, 2 * D, false);

        const h_ev_tmp = try allocator.alloc(f32, L * K * 3 * D);
        defer allocator.free(h_ev_tmp);
        for (m.dec_layers) |l| {
            for (0..L) |i| {
                for (0..K) |k| {
                    const j: usize = E_idx[i * K + k];
                    const dst = h_ev_tmp[(i * K + k) * 3 * D ..][0 .. 3 * D];
                    @memcpy(dst[0 .. 2 * D], h_ef[(i * K + k) * 2 * D ..][0 .. 2 * D]);
                    @memcpy(dst[2 * D .. 3 * D], h_v_dec[j * D ..][0..D]);
                }
            }
            try runDecLayer(allocator, l, h_v_dec, h_ev_tmp, mask, null, L, K, 3 * D);
        }

        compute.linear(h_v_dec, m.w_torsions.w, m.w_torsions.b, tors_raw, L, 36, D, false);
        for (0..L) |i| {
            for (0..4) |chi| {
                for (0..NUM_MIX) |mx| {
                    const base = i * 36 + (chi * NUM_MIX + mx) * 3;
                    const idx = (i * 4 + chi) * NUM_MIX + mx;
                    mean[idx] = tors_raw[base + 0];
                    conc[idx] = 0.1 + softplus(tors_raw[base + 1]);
                    mix_logits[idx] = tors_raw[base + 2];
                }
            }
            const aa_af2 = af2.mpnn_to_af2[S[i]];
            var chis_sc: [4][2]f32 = undefined;
            for (0..4) |chi| {
                const idx = (i * 4 + chi) * NUM_MIX;
                const ang = pickChiAngle(
                    mean[idx..][0..3].*,
                    conc[idx..][0..3].*,
                    mix_logits[idx..][0..3].*,
                    &rng,
                    num_samples,
                );
                chi_angles[i][chi] = ang;
                chis_sc[chi] = .{ @sin(ang), @cos(ang) };
            }
            reconstructAtom14(rigids[i], aa_af2, chis_sc, &xyz14[i], &mask14[i]);
            // Preserve exact input backbone atoms N, CA, C, O
            if (mask[i] > 0.5) {
                xyz14[i][0] = N[i];
                xyz14[i][1] = CA[i];
                xyz14[i][2] = C[i];
                xyz14[i][3] = O[i];
            } else {
                @memset(&mask14[i], 0.0);
                for (0..14) |a| xyz14[i][a] = .{ 0, 0, 0 };
            }
        }
    }

    return .{
        .allocator = allocator,
        .L = L,
        .xyz14 = xyz14,
        .mask14 = mask14,
        .mean = mean,
        .concentration = conc,
        .mix_logits = mix_logits,
        .chi_angles = chi_angles,
        .seq_mpnn = S,
    };
}

/// Write packed all-atom structure (plus original hetero context atoms) to a PDB file.
pub fn writePackedPdb(
    path: []const u8,
    st: *const structure.Structure,
    res: *const PackResult,
) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(res.allocator);

    var serial: usize = 1;
    for (0..res.L) |i| {
        const r = st.residues[i];
        const aa_af2 = af2.mpnn_to_af2[res.seq_mpnn[i]];
        const rn3 = af2.af2_restype_3[aa_af2];
        var seq_buf: [8]u8 = undefined;
        const seq_str = if (r.resseq < 0)
            try std.fmt.bufPrint(&seq_buf, "-{d}", .{@abs(r.resseq)})
        else
            try std.fmt.bufPrint(&seq_buf, "{d}", .{@abs(r.resseq)});
        for (0..14) |a| {
            if (res.mask14[i][a] < 0.5) continue;
            const aname = af2.atom14_names[aa_af2][a];
            if (aname.len == 0) continue;
            const elem = aname[0];
            const pos = res.xyz14[i][a];
            var line_buf: [128]u8 = undefined;
            const line = try std.fmt.bufPrint(
                &line_buf,
                "ATOM  {d:>5} {s:<4} {s:>3} {c}{s:>4}{c}   {d:>8.3}{d:>8.3}{d:>8.3}  1.00 50.00          {c:>2}\n",
                .{ serial % 100000, aname, rn3, r.chain_id, seq_str, r.icode, pos[0], pos[1], pos[2], elem },
            );
            try buf.appendSlice(res.allocator, line);
            serial += 1;
        }
    }
    for (st.context_atoms) |ca| {
        const rn = if (ca.resname_len > 0) ca.resName() else "LIG";
        const elem = structure.symbolFromElement(ca.element);
        var line_buf: [128]u8 = undefined;
        const line = try std.fmt.bufPrint(
            &line_buf,
            "HETATM{d:>5} {s:<4} {s:>3} {c}{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00 50.00          {s:>2}\n",
            .{ serial % 100000, elem, rn, ca.chain_id, @as(u32, 1), ca.pos[0], ca.pos[1], ca.pos[2], elem },
        );
        try buf.appendSlice(res.allocator, line);
        serial += 1;
    }
    try buf.appendSlice(res.allocator, "END\n");

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
}

test "makeBackboneRigid and reconstructAtom14 preserve ideal N/CA/C geometry" {
    const n: [3]f32 = .{ -0.525, 1.363, 0.0 };
    const ca: [3]f32 = .{ 0.0, 0.0, 0.0 };
    const c: [3]f32 = .{ 1.526, 0.0, 0.0 };
    const r = makeBackboneRigid(n, ca, c);
    var xyz14: [14][3]f32 = undefined;
    var mask14: [14]f32 = undefined;
    const zero_chi: [4][2]f32 = .{ .{ 0, 1 }, .{ 0, 1 }, .{ 0, 1 }, .{ 0, 1 } };
    reconstructAtom14(r, 0, zero_chi, &xyz14, &mask14); // ALA (5 heavy atoms)
    try std.testing.expectEqual(@as(f32, 1.0), mask14[0]);
    try std.testing.expectEqual(@as(f32, 1.0), mask14[4]);
    try std.testing.expectEqual(@as(f32, 0.0), mask14[5]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), compute.vec3Dist(xyz14[1], ca), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.526), compute.vec3Dist(xyz14[2], ca), 1e-2);
}
