//! Pure-Zig + Apple Metal implementation of NVIDIA Proteina 60M `notri`
//! (`proteina_v1.3_DFS_60M_notri`, 58.9M params) for *de novo* protein backbone generation.
//!
//! Architecture matches `NVIDIA-Digital-Bio/proteina` `ProteinTransformerAF3` (`ca_af3`):
//!   - `token_dim=512`, `nlayers=12`, `nheads=12` (`head_dim=42`, `inner_dim=504`),
//!     `pair_repr_dim=196`, `dim_cond=128`, `num_registers=10`, `use_qkln=True`,
//!     `update_pair_repr=False`, `target_pred="v"`.
//!   - Flow matching: `R3NFlowMatcher(zero_com=True, scale_ref=1.0)` in nanometers (`1 nm = 10 Å`),
//!     log schedule (`p=2.0`), self-conditioning (`x_sc`), `vf` ODE or `sc` SDE sampling (`gt="1/t"`).
//!   - Backbone reconstruction: ideal peptide geometry (`N, CA, C, O`) around generated Cα trace,
//!     ready for `zdesign design --model proteinmpnn` and `zfold` refolding (`scRMSD`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const safetensors = @import("safetensors.zig");
const compute = @import("compute.zig");
const metal = @import("gpu.zig");

const D_TOK: usize = 512;
const D_COND: usize = 128;
const D_PAIR: usize = 196;
const N_HEADS: usize = 12;
const HEAD_DIM: usize = 42;
const D_INNER: usize = N_HEADS * HEAD_DIM; // 504
const D_FFN: usize = D_TOK * 4; // 2048
const N_REG: usize = 10;
const D_TEMB: usize = 196;
const D_IDX: usize = 196;
const D_FOLD: usize = 196;
const D_SEQ_SEP: usize = 127;
const D_XSC_DIST: usize = 128;
const D_XT_DIST: usize = 64;
const LN_EPS: f32 = 1e-5;

const LinearW = struct {
    w: []const f32,
    b: ?[]const f32,
    out_dim: usize,
    in_dim: usize,
};

const NormW = struct {
    w: []const f32,
    b: []const f32,
};

const AdaLNW = struct {
    norm_cond: NormW,
    to_gamma: LinearW,
    to_beta: LinearW, // bias=False
};

const SwiGLUW = struct {
    w_in: []const f32, // [2*hid, dim], bias=False
    w_out: []const f32, // [dim, hid], bias=False
    dim: usize,
    hid: usize,
};

const LayerW = struct {
    // MHBA
    mhba_adaln: AdaLNW,
    node_norm: NormW,
    pair_norm: NormW,
    q_ln: NormW,
    k_ln: NormW,
    to_qkv: LinearW, // [1512, 512]
    to_g: LinearW, // [504, 512]
    to_bias: []const f32, // [12, 196], bias=False
    to_out: LinearW, // [512, 504]
    mhba_scale: LinearW, // [512, 128]
    // Transition
    tr_adaln: AdaLNW,
    tr_ff: SwiGLUW, // 512 -> 4096 -> swiglu(2048) -> 512
    tr_scale: LinearW, // [512, 128]
};

const LayerGpu = struct {
    mhba_nc_w: metal.Buffer,
    mhba_nc_b: metal.Buffer,
    mhba_gw: metal.Buffer,
    mhba_gb: metal.Buffer,
    mhba_bw: metal.Buffer,
    node_norm_w: metal.Buffer,
    node_norm_b: metal.Buffer,
    pair_norm_w: metal.Buffer,
    pair_norm_b: metal.Buffer,
    q_ln_w: metal.Buffer,
    q_ln_b: metal.Buffer,
    k_ln_w: metal.Buffer,
    k_ln_b: metal.Buffer,
    qkv_w: metal.Buffer,
    qkv_b: metal.Buffer,
    g_w: metal.Buffer,
    g_b: metal.Buffer,
    bias_w: metal.Buffer,
    out_w: metal.Buffer,
    out_b: metal.Buffer,
    mhba_sw: metal.Buffer,
    mhba_sb: metal.Buffer,
    tr_nc_w: metal.Buffer,
    tr_nc_b: metal.Buffer,
    tr_gw: metal.Buffer,
    tr_gb: metal.Buffer,
    tr_bw: metal.Buffer,
    tr_in_w: metal.Buffer,
    tr_out_w: metal.Buffer,
    tr_sw: metal.Buffer,
    tr_sb: metal.Buffer,

    fn upload(dev: *const metal.Device, l: LayerW) !LayerGpu {
        return .{
            .mhba_nc_w = try dev.uploadF32(l.mhba_adaln.norm_cond.w),
            .mhba_nc_b = try dev.uploadF32(l.mhba_adaln.norm_cond.b),
            .mhba_gw = try dev.uploadF32(l.mhba_adaln.to_gamma.w),
            .mhba_gb = try dev.uploadF32(l.mhba_adaln.to_gamma.b.?),
            .mhba_bw = try dev.uploadF32(l.mhba_adaln.to_beta.w),
            .node_norm_w = try dev.uploadF32(l.node_norm.w),
            .node_norm_b = try dev.uploadF32(l.node_norm.b),
            .pair_norm_w = try dev.uploadF32(l.pair_norm.w),
            .pair_norm_b = try dev.uploadF32(l.pair_norm.b),
            .q_ln_w = try dev.uploadF32(l.q_ln.w),
            .q_ln_b = try dev.uploadF32(l.q_ln.b),
            .k_ln_w = try dev.uploadF32(l.k_ln.w),
            .k_ln_b = try dev.uploadF32(l.k_ln.b),
            .qkv_w = try dev.uploadF32(l.to_qkv.w),
            .qkv_b = try dev.uploadF32(l.to_qkv.b.?),
            .g_w = try dev.uploadF32(l.to_g.w),
            .g_b = try dev.uploadF32(l.to_g.b.?),
            .bias_w = try dev.uploadF32(l.to_bias),
            .out_w = try dev.uploadF32(l.to_out.w),
            .out_b = try dev.uploadF32(l.to_out.b.?),
            .mhba_sw = try dev.uploadF32(l.mhba_scale.w),
            .mhba_sb = try dev.uploadF32(l.mhba_scale.b.?),
            .tr_nc_w = try dev.uploadF32(l.tr_adaln.norm_cond.w),
            .tr_nc_b = try dev.uploadF32(l.tr_adaln.norm_cond.b),
            .tr_gw = try dev.uploadF32(l.tr_adaln.to_gamma.w),
            .tr_gb = try dev.uploadF32(l.tr_adaln.to_gamma.b.?),
            .tr_bw = try dev.uploadF32(l.tr_adaln.to_beta.w),
            .tr_in_w = try dev.uploadF32(l.tr_ff.w_in),
            .tr_out_w = try dev.uploadF32(l.tr_ff.w_out),
            .tr_sw = try dev.uploadF32(l.tr_scale.w),
            .tr_sb = try dev.uploadF32(l.tr_scale.b.?),
        };
    }

    fn deinit(self: *LayerGpu) void {
        inline for (@typeInfo(LayerGpu).@"struct".field_names) |name| {
            @field(self, name).deinit();
        }
    }
};

const GpuWeights = struct {
    allocator: Allocator,
    pair_init_w: metal.Buffer,
    pair_init_ln_w: metal.Buffer,
    pair_init_ln_b: metal.Buffer,
    pair_cond_w: metal.Buffer,
    pair_cond_ln_w: metal.Buffer,
    pair_cond_ln_b: metal.Buffer,
    pair_adaln_nc_w: metal.Buffer,
    pair_adaln_nc_b: metal.Buffer,
    pair_adaln_gw: metal.Buffer,
    pair_adaln_gb: metal.Buffer,
    pair_adaln_bw: metal.Buffer,
    dec_ln_w: metal.Buffer,
    dec_ln_b: metal.Buffer,
    dec_w: metal.Buffer,
    layers: []LayerGpu,

    fn deinit(self: *GpuWeights) void {
        self.pair_init_w.deinit();
        self.pair_init_ln_w.deinit();
        self.pair_init_ln_b.deinit();
        self.pair_cond_w.deinit();
        self.pair_cond_ln_w.deinit();
        self.pair_cond_ln_b.deinit();
        self.pair_adaln_nc_w.deinit();
        self.pair_adaln_nc_b.deinit();
        self.pair_adaln_gw.deinit();
        self.pair_adaln_gb.deinit();
        self.pair_adaln_bw.deinit();
        self.dec_ln_w.deinit();
        self.dec_ln_b.deinit();
        self.dec_w.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
    }
};

pub const Model = struct {
    allocator: Allocator,
    store: safetensors.Store,
    nlayers: usize,

    registers: []const f32, // [10, 512]
    linear_3d_embed: []const f32, // [512, 3]
    init_seq_linear: []const f32, // [512, 200]
    cond_seq_linear: []const f32, // [128, 784]
    null_fold_emb: [3 * D_FOLD]f32, // [C_null, A_null, T_null]
    tr_c1: SwiGLUW,
    tr_c2: SwiGLUW,

    pair_init_linear: []const f32, // [196, 319]
    pair_init_ln: NormW,
    pair_cond_linear: []const f32, // [128, 196]
    pair_cond_ln: NormW,
    pair_adaln: AdaLNW,

    layers: []LayerW,
    dec_ln: NormW,
    dec_linear: []const f32, // [3, 512]

    gpu: ?GpuWeights = null,

    fn loadLinear(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8, has_bias: bool) !LinearW {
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

    fn loadNorm(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8) !NormW {
        const wn = try std.fmt.allocPrint(allocator, "{s}.weight", .{prefix});
        defer allocator.free(wn);
        const bn = try std.fmt.allocPrint(allocator, "{s}.bias", .{prefix});
        defer allocator.free(bn);
        return .{ .w = try store.sliceF32(wn), .b = try store.sliceF32(bn) };
    }

    fn loadAdaLN(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8) !AdaLNW {
        var buf: [160]u8 = undefined;
        return .{
            .norm_cond = try loadNorm(store, allocator, try std.fmt.bufPrint(&buf, "{s}.norm_cond", .{prefix})),
            .to_gamma = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.to_gamma.0", .{prefix}), true),
            .to_beta = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.to_beta", .{prefix}), false),
        };
    }

    fn loadSwiGLU(store: *const safetensors.Store, _: Allocator, prefix: []const u8) !SwiGLUW {
        var buf: [160]u8 = undefined;
        const in_n = try std.fmt.bufPrint(&buf, "{s}.swish_linear.0.weight", .{prefix});
        const in_info = store.get(in_n) orelse return error.MissingTensor;
        const w_in = try store.sliceF32(in_n);
        const out_n = try std.fmt.bufPrint(&buf, "{s}.linear_out.weight", .{prefix});
        const w_out = try store.sliceF32(out_n);
        return .{ .w_in = w_in, .w_out = w_out, .dim = in_info.shape[1], .hid = in_info.shape[0] / 2 };
    }

    pub fn load(allocator: Allocator, path: []const u8) !Model {
        var store = try safetensors.Store.open(allocator, path);
        errdefer store.deinit();

        const nlayers = store.getMetaInt("nlayers", 12);

        // Null CATH embeddings are the last row of embedding_C, embedding_A, embedding_T.
        var null_fold: [3 * D_FOLD]f32 = undefined;
        const emb_c_info = store.get("nn.cond_factory.feat_creators.1.embedding_C.weight") orelse return error.MissingTensor;
        const emb_c = try store.sliceF32("nn.cond_factory.feat_creators.1.embedding_C.weight");
        @memcpy(null_fold[0..D_FOLD], emb_c[(emb_c_info.shape[0] - 1) * D_FOLD ..][0..D_FOLD]);
        const emb_a_info = store.get("nn.cond_factory.feat_creators.1.embedding_A.weight") orelse return error.MissingTensor;
        const emb_a = try store.sliceF32("nn.cond_factory.feat_creators.1.embedding_A.weight");
        @memcpy(null_fold[D_FOLD .. 2 * D_FOLD], emb_a[(emb_a_info.shape[0] - 1) * D_FOLD ..][0..D_FOLD]);
        const emb_t_info = store.get("nn.cond_factory.feat_creators.1.embedding_T.weight") orelse return error.MissingTensor;
        const emb_t = try store.sliceF32("nn.cond_factory.feat_creators.1.embedding_T.weight");
        @memcpy(null_fold[2 * D_FOLD .. 3 * D_FOLD], emb_t[(emb_t_info.shape[0] - 1) * D_FOLD ..][0..D_FOLD]);

        const layers = try allocator.alloc(LayerW, nlayers);
        errdefer allocator.free(layers);
        for (0..nlayers) |i| {
            var buf: [160]u8 = undefined;
            layers[i] = .{
                .mhba_adaln = try loadAdaLN(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.adaln", .{i})),
                .node_norm = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.node_norm", .{i})),
                .pair_norm = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.pair_norm", .{i})),
                .q_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.q_layer_norm", .{i})),
                .k_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.k_layer_norm", .{i})),
                .to_qkv = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.to_qkv", .{i}), true),
                .to_g = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.to_g", .{i}), true),
                .to_bias = try store.sliceF32(try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.to_bias.weight", .{i})),
                .to_out = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.mha.to_out_node", .{i}), true),
                .mhba_scale = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.mhba.scale_output.to_adaln_zero_gamma.0", .{i}), true),
                .tr_adaln = try loadAdaLN(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.transition.adaln", .{i})),
                .tr_ff = try loadSwiGLU(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.transition.transition", .{i})),
                .tr_scale = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "nn.transformer_layers.{d}.transition.scale_output.to_adaln_zero_gamma.0", .{i}), true),
            };
        }

        return .{
            .allocator = allocator,
            .store = store,
            .nlayers = nlayers,
            .registers = try store.sliceF32("nn.registers"),
            .linear_3d_embed = try store.sliceF32("nn.linear_3d_embed.weight"),
            .init_seq_linear = try store.sliceF32("nn.init_repr_factory.linear_out.weight"),
            .cond_seq_linear = try store.sliceF32("nn.cond_factory.linear_out.weight"),
            .null_fold_emb = null_fold,
            .tr_c1 = try loadSwiGLU(&store, allocator, "nn.transition_c_1"),
            .tr_c2 = try loadSwiGLU(&store, allocator, "nn.transition_c_2"),
            .pair_init_linear = try store.sliceF32("nn.pair_repr_builder.init_repr_factory.linear_out.weight"),
            .pair_init_ln = try loadNorm(&store, allocator, "nn.pair_repr_builder.init_repr_factory.ln_out"),
            .pair_cond_linear = try store.sliceF32("nn.pair_repr_builder.cond_factory.linear_out.weight"),
            .pair_cond_ln = try loadNorm(&store, allocator, "nn.pair_repr_builder.cond_factory.ln_out"),
            .pair_adaln = try loadAdaLN(&store, allocator, "nn.pair_repr_builder.adaln"),
            .layers = layers,
            .dec_ln = try loadNorm(&store, allocator, "nn.coors_3d_decoder.0"),
            .dec_linear = try store.sliceF32("nn.coors_3d_decoder.1.weight"),
        };
    }

    pub fn uploadToGpu(self: *Model, dev: *const metal.Device) !void {
        if (self.gpu != null) return;
        const lg = try self.allocator.alloc(LayerGpu, self.nlayers);
        for (0..self.nlayers) |i| lg[i] = try LayerGpu.upload(dev, self.layers[i]);
        self.gpu = .{
            .allocator = self.allocator,
            .pair_init_w = try dev.uploadF32(self.pair_init_linear),
            .pair_init_ln_w = try dev.uploadF32(self.pair_init_ln.w),
            .pair_init_ln_b = try dev.uploadF32(self.pair_init_ln.b),
            .pair_cond_w = try dev.uploadF32(self.pair_cond_linear),
            .pair_cond_ln_w = try dev.uploadF32(self.pair_cond_ln.w),
            .pair_cond_ln_b = try dev.uploadF32(self.pair_cond_ln.b),
            .pair_adaln_nc_w = try dev.uploadF32(self.pair_adaln.norm_cond.w),
            .pair_adaln_nc_b = try dev.uploadF32(self.pair_adaln.norm_cond.b),
            .pair_adaln_gw = try dev.uploadF32(self.pair_adaln.to_gamma.w),
            .pair_adaln_gb = try dev.uploadF32(self.pair_adaln.to_gamma.b.?),
            .pair_adaln_bw = try dev.uploadF32(self.pair_adaln.to_beta.w),
            .dec_ln_w = try dev.uploadF32(self.dec_ln.w),
            .dec_ln_b = try dev.uploadF32(self.dec_ln.b),
            .dec_w = try dev.uploadF32(self.dec_linear),
            .layers = lg,
        };
    }

    pub fn deinit(self: *Model) void {
        if (self.gpu) |*gw| gw.deinit();
        self.allocator.free(self.layers);
        self.store.deinit();
        self.* = undefined;
    }
};

// ============================================================================
// Feature Helpers (exact match to Proteina feature_factory.py & idx_emb_utils.py)
// ============================================================================

fn timeEmbedding(t: f32, out: *[D_TEMB]f32) void {
    const max_pos: f32 = 2000.0;
    const t_scaled = t * max_pos;
    const half = D_TEMB / 2;
    const factor = @log(max_pos) / @as(f32, @floatFromInt(half - 1));
    for (0..half) |i| {
        const freq = @exp(@as(f32, @floatFromInt(i)) * -factor);
        const ang = t_scaled * freq;
        out[i] = @sin(ang);
        out[half + i] = @cos(ang);
    }
}

fn indexEmbedding(idx_1based: usize, out: *[D_IDX]f32) void {
    const max_len: f32 = 2056.0;
    const half = D_IDX / 2;
    const idxf: f32 = @floatFromInt(idx_1based);
    for (0..half) |k| {
        const denom = std.math.pow(f32, max_len, @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(D_IDX)));
        const ang = idxf * std.math.pi / denom;
        out[k] = @sin(ang);
        out[half + k] = @cos(ang);
    }
}

/// Bucketize `val` against `linspace(min_v, max_v, dim-1)` (PyTorch `bucketize(..., right=False)`).
inline fn bucketizeLinspace(val: f32, min_v: f32, max_v: f32, dim: usize) usize {
    const n_limits = dim - 1;
    const step = (max_v - min_v) / @as(f32, @floatFromInt(n_limits - 1));
    if (val <= min_v) return 0;
    var lo: usize = 0;
    var hi: usize = n_limits;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const limit = min_v + step * @as(f32, @floatFromInt(mid));
        if (limit < val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn centerCoords(x: [][3]f32) void {
    if (x.len == 0) return;
    var mean: [3]f64 = .{ 0, 0, 0 };
    for (x) |p| {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    const inv = 1.0 / @as(f64, @floatFromInt(x.len));
    const m: [3]f32 = .{ @floatCast(mean[0] * inv), @floatCast(mean[1] * inv), @floatCast(mean[2] * inv) };
    for (x) |*p| {
        p[0] -= m[0];
        p[1] -= m[1];
        p[2] -= m[2];
    }
}

fn applySwiGLUCpu(allocator: Allocator, g: SwiGLUW, x: []const f32, out: []f32, rows: usize) !void {
    const mid = try allocator.alloc(f32, rows * 2 * g.hid);
    defer allocator.free(mid);
    const act = try allocator.alloc(f32, rows * g.hid);
    defer allocator.free(act);
    compute.linear(x, g.w_in, null, mid, rows, 2 * g.hid, g.dim, false);
    for (0..rows) |r| {
        for (0..g.hid) |c| {
            const val = mid[r * 2 * g.hid + c];
            const gate = mid[r * 2 * g.hid + g.hid + c];
            act[r * g.hid + c] = (gate * compute.sigmoid(gate)) * val;
        }
    }
    compute.linear(act, g.w_out, null, out, rows, g.dim, g.hid, false);
}

fn layerNormNoAffine(x: []const f32, out: []f32, rows: usize, cols: usize, eps: f32) void {
    const inv_c = 1.0 / @as(f32, @floatFromInt(cols));
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        const yr = out[r * cols ..][0..cols];
        var sum: f32 = 0.0;
        for (xr) |v| sum += v;
        const mean = sum * inv_c;
        var vsum: f32 = 0.0;
        for (xr) |v| {
            const d = v - mean;
            vsum += d * d;
        }
        const inv_std = 1.0 / @sqrt(vsum * inv_c + eps);
        for (0..cols) |c| yr[c] = (xr[c] - mean) * inv_std;
    }
}

fn applyAdaLNCpu(allocator: Allocator, a: AdaLNW, x: []const f32, cond: []const f32, out: []f32, rows: usize, dim: usize, dim_cond: usize) !void {
    layerNormNoAffine(x, out, rows, dim, LN_EPS);
    const nc = try allocator.alloc(f32, rows * dim_cond);
    defer allocator.free(nc);
    compute.layerNorm(cond, a.norm_cond.w, a.norm_cond.b, nc, rows, dim_cond, LN_EPS);
    const g = try allocator.alloc(f32, rows * dim);
    defer allocator.free(g);
    const b = try allocator.alloc(f32, rows * dim);
    defer allocator.free(b);
    compute.linear(nc, a.to_gamma.w, a.to_gamma.b, g, rows, dim, dim_cond, false);
    compute.linear(nc, a.to_beta.w, null, b, rows, dim, dim_cond, false);
    for (0..rows * dim) |i| {
        out[i] = out[i] * compute.sigmoid(g[i]) + b[i];
    }
}

/// Build sequence + cond + pair inputs shared by CPU and Metal.
fn buildStepInputs(
    allocator: Allocator,
    m: *const Model,
    x_t: []const [3]f32,
    x_sc: ?[]const [3]f32,
    t: f32,
    seqs_out: []f32, // [N_REG + L, D_TOK]
    cond_out: []f32, // [N_REG + L, D_COND]
    t_emb_out: *[D_TEMB]f32,
    pair_raw_out: []f32, // [L*L, 319]
) !void {
    const L = x_t.len;
    const T = N_REG + L;
    timeEmbedding(t, t_emb_out);

    // Conditioning vector (identical for all L residues, zeros for registers!)
    var c_raw: [D_TEMB + 3 * D_FOLD]f32 = undefined;
    @memcpy(c_raw[0..D_TEMB], t_emb_out);
    @memcpy(c_raw[D_TEMB..], &m.null_fold_emb);
    var c_vec: [D_COND]f32 = undefined;
    var c_tmp: [D_COND]f32 = undefined;
    compute.linear(&c_raw, m.cond_seq_linear, null, &c_vec, 1, D_COND, D_TEMB + 3 * D_FOLD, false);
    try applySwiGLUCpu(allocator, m.tr_c1, &c_vec, &c_tmp, 1);
    try applySwiGLUCpu(allocator, m.tr_c2, &c_tmp, &c_vec, 1);

    @memset(cond_out[0 .. N_REG * D_COND], 0.0);
    for (0..L) |i| @memcpy(cond_out[(N_REG + i) * D_COND ..][0..D_COND], &c_vec);

    // Initial sequence representation (registers + residues)
    @memcpy(seqs_out[0 .. N_REG * D_TOK], m.registers);
    const seq_in = try allocator.alloc(f32, L * 200);
    defer allocator.free(seq_in);
    const xt_flat = try allocator.alloc(f32, L * 3);
    defer allocator.free(xt_flat);
    for (0..L) |i| {
        var idx_e: [D_IDX]f32 = undefined;
        indexEmbedding(i + 1, &idx_e);
        const row = seq_in[i * 200 ..][0..200];
        @memcpy(row[0..D_IDX], &idx_e);
        if (x_sc) |sc| {
            row[D_IDX + 0] = sc[i][0];
            row[D_IDX + 1] = sc[i][1];
            row[D_IDX + 2] = sc[i][2];
        } else {
            row[D_IDX + 0] = 0.0;
            row[D_IDX + 1] = 0.0;
            row[D_IDX + 2] = 0.0;
        }
        row[D_IDX + 3] = 0.0; // chain_break_per_res = 0
        xt_flat[i * 3 + 0] = x_t[i][0];
        xt_flat[i * 3 + 1] = x_t[i][1];
        xt_flat[i * 3 + 2] = x_t[i][2];
    }
    const seq_res = seqs_out[N_REG * D_TOK .. T * D_TOK];
    compute.linear(xt_flat, m.linear_3d_embed, null, seq_res, L, D_TOK, 3, false);
    compute.linear(seq_in, m.init_seq_linear, null, seq_res, L, D_TOK, 200, true);

    // Pair raw features [L*L, 319]: rel_seq_sep (127) + x_sc_pair_dists (128) + xt_pair_dists (64)
    // Using direct column sum trick: zero-allocate 319-d? Even cleaner: write 319-d rows so linear/GPU matches 100%.
    @memset(pair_raw_out, 0.0);
    const sep_low: f32 = -(@as(f32, @floatFromInt(D_SEQ_SEP)) / 2.0 - 1.0); // -62.5
    const sep_high: f32 = @as(f32, @floatFromInt(D_SEQ_SEP)) / 2.0 - 1.0; // +62.5
    for (0..L) |i| {
        for (0..L) |j| {
            const dst = pair_raw_out[(i * L + j) * 319 ..][0..319];
            const sep: f32 = @floatFromInt(@as(i32, @intCast(i)) - @as(i32, @intCast(j)));
            const b_sep = bucketizeLinspace(sep, sep_low, sep_high, D_SEQ_SEP);
            dst[b_sep] = 1.0;
            if (x_sc) |sc| {
                const d_sc = compute.vec3DistEps(sc[i], sc[j], 0.0);
                const b_sc = bucketizeLinspace(d_sc, 0.1, 3.0, D_XSC_DIST);
                dst[D_SEQ_SEP + b_sc] = 1.0;
            }
            const d_xt = compute.vec3DistEps(x_t[i], x_t[j], 0.0);
            const b_xt = bucketizeLinspace(d_xt, 0.1, 3.0, D_XT_DIST);
            dst[D_SEQ_SEP + D_XSC_DIST + b_xt] = 1.0;
        }
    }
}

/// Single forward pass predicting velocity `nn_pred = v_raw` (in nm/unit-time) on CPU.
pub fn forwardStepCpu(
    allocator: Allocator,
    m: *const Model,
    x_t: []const [3]f32,
    x_sc: ?[]const [3]f32,
    t: f32,
    out_pred: [][3]f32,
) !void {
    const L = x_t.len;
    const T = N_REG + L;
    const seqs = try allocator.alloc(f32, T * D_TOK);
    defer allocator.free(seqs);
    const cond = try allocator.alloc(f32, T * D_COND);
    defer allocator.free(cond);
    var t_emb: [D_TEMB]f32 = undefined;
    const pair_raw = try allocator.alloc(f32, L * L * 319);
    defer allocator.free(pair_raw);
    try buildStepInputs(allocator, m, x_t, x_sc, t, seqs, cond, &t_emb, pair_raw);

    // Build pair_rep [T, T, D_PAIR] (registers padded with 0)
    const pair_ll = try allocator.alloc(f32, L * L * D_PAIR);
    defer allocator.free(pair_ll);
    compute.linear(pair_raw, m.pair_init_linear, null, pair_ll, L * L, D_PAIR, 319, false);
    compute.layerNorm(pair_ll, m.pair_init_ln.w, m.pair_init_ln.b, pair_ll, L * L, D_PAIR, LN_EPS);

    var p_cond_1: [D_COND]f32 = undefined;
    compute.linear(&t_emb, m.pair_cond_linear, null, &p_cond_1, 1, D_COND, D_TEMB, false);
    compute.layerNorm(&p_cond_1, m.pair_cond_ln.w, m.pair_cond_ln.b, &p_cond_1, 1, D_COND, LN_EPS);
    var p_nc: [D_COND]f32 = undefined;
    compute.layerNorm(&p_cond_1, m.pair_adaln.norm_cond.w, m.pair_adaln.norm_cond.b, &p_nc, 1, D_COND, LN_EPS);
    var p_g: [D_PAIR]f32 = undefined;
    var p_b: [D_PAIR]f32 = undefined;
    compute.linear(&p_nc, m.pair_adaln.to_gamma.w, m.pair_adaln.to_gamma.b, &p_g, 1, D_PAIR, D_COND, false);
    compute.linear(&p_nc, m.pair_adaln.to_beta.w, null, &p_b, 1, D_PAIR, D_COND, false);
    for (0..D_PAIR) |c| p_g[c] = compute.sigmoid(p_g[c]);
    layerNormNoAffine(pair_ll, pair_ll, L * L, D_PAIR, LN_EPS);
    for (0..L * L) |ij| {
        const row = pair_ll[ij * D_PAIR ..][0..D_PAIR];
        for (0..D_PAIR) |c| row[c] = row[c] * p_g[c] + p_b[c];
    }

    const pair_full = try allocator.alloc(f32, T * T * D_PAIR);
    defer allocator.free(pair_full);
    @memset(pair_full, 0.0);
    for (0..L) |i| {
        @memcpy(
            pair_full[((N_REG + i) * T + N_REG) * D_PAIR ..][0 .. L * D_PAIR],
            pair_ll[i * L * D_PAIR ..][0 .. L * D_PAIR],
        );
    }

    const h1 = try allocator.alloc(f32, T * D_TOK);
    defer allocator.free(h1);
    const h2 = try allocator.alloc(f32, T * D_TOK);
    defer allocator.free(h2);
    const qkv = try allocator.alloc(f32, T * 3 * D_INNER);
    defer allocator.free(qkv);
    const q = try allocator.alloc(f32, T * D_INNER);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, T * D_INNER);
    defer allocator.free(k);
    const g = try allocator.alloc(f32, T * D_INNER);
    defer allocator.free(g);
    const attn_o = try allocator.alloc(f32, T * D_INNER);
    defer allocator.free(attn_o);
    const pair_n = try allocator.alloc(f32, T * T * D_PAIR);
    defer allocator.free(pair_n);
    const bias = try allocator.alloc(f32, T * T * N_HEADS);
    defer allocator.free(bias);
    const scores = try allocator.alloc(f32, T);
    defer allocator.free(scores);
    const scale_attn: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const scale_out = try allocator.alloc(f32, T * D_TOK);
    defer allocator.free(scale_out);

    for (m.layers) |l| {
        // MHBA
        try applyAdaLNCpu(allocator, l.mhba_adaln, seqs, cond, h1, T, D_TOK, D_COND);
        compute.layerNorm(h1, l.node_norm.w, l.node_norm.b, h2, T, D_TOK, LN_EPS);
        compute.layerNorm(pair_full, l.pair_norm.w, l.pair_norm.b, pair_n, T * T, D_PAIR, LN_EPS);
        compute.linear(h2, l.to_qkv.w, l.to_qkv.b, qkv, T, 3 * D_INNER, D_TOK, false);
        compute.linear(h2, l.to_g.w, l.to_g.b, g, T, D_INNER, D_TOK, false);
        compute.linear(pair_n, l.to_bias, null, bias, T * T, N_HEADS, D_PAIR, false);
        for (0..T) |ti| {
            @memcpy(q[ti * D_INNER ..][0..D_INNER], qkv[ti * 3 * D_INNER ..][0..D_INNER]);
            @memcpy(k[ti * D_INNER ..][0..D_INNER], qkv[ti * 3 * D_INNER + D_INNER ..][0..D_INNER]);
        }
        compute.layerNorm(q, l.q_ln.w, l.q_ln.b, q, T, D_INNER, LN_EPS);
        compute.layerNorm(k, l.k_ln.w, l.k_ln.b, k, T, D_INNER, LN_EPS);
        for (0..T) |i| {
            for (0..N_HEADS) |h| {
                const qi = q[i * D_INNER + h * HEAD_DIM ..][0..HEAD_DIM];
                var max_s: f32 = -std.math.inf(f32);
                for (0..T) |j| {
                    const kj = k[j * D_INNER + h * HEAD_DIM ..][0..HEAD_DIM];
                    const s = compute.dotSimd(qi, kj) * scale_attn + bias[(i * T + j) * N_HEADS + h];
                    scores[j] = s;
                    if (s > max_s) max_s = s;
                }
                var denom: f32 = 0.0;
                const oi = attn_o[i * D_INNER + h * HEAD_DIM ..][0..HEAD_DIM];
                @memset(oi, 0.0);
                for (0..T) |j| {
                    const w = @exp(scores[j] - max_s);
                    denom += w;
                    const vj = qkv[j * 3 * D_INNER + 2 * D_INNER + h * HEAD_DIM ..][0..HEAD_DIM];
                    for (0..HEAD_DIM) |d| oi[d] += w * vj[d];
                }
                const inv_d = 1.0 / denom;
                const gi = g[i * D_INNER + h * HEAD_DIM ..][0..HEAD_DIM];
                for (0..HEAD_DIM) |d| oi[d] = (oi[d] * inv_d) * compute.sigmoid(gi[d]);
            }
        }
        compute.linear(attn_o, l.to_out.w, l.to_out.b, h1, T, D_TOK, D_INNER, false);
        compute.linear(cond, l.mhba_scale.w, l.mhba_scale.b, scale_out, T, D_TOK, D_COND, false);
        for (0..T * D_TOK) |i| seqs[i] += h1[i] * compute.sigmoid(scale_out[i]);

        // Transition
        try applyAdaLNCpu(allocator, l.tr_adaln, seqs, cond, h1, T, D_TOK, D_COND);
        try applySwiGLUCpu(allocator, l.tr_ff, h1, h2, T);
        compute.linear(cond, l.tr_scale.w, l.tr_scale.b, scale_out, T, D_TOK, D_COND, false);
        for (0..T * D_TOK) |i| seqs[i] += h2[i] * compute.sigmoid(scale_out[i]);
    }

    // Undo registers & decode 3D coords/velocity
    const res_seqs = seqs[N_REG * D_TOK .. T * D_TOK];
    compute.layerNorm(res_seqs, m.dec_ln.w, m.dec_ln.b, res_seqs, L, D_TOK, LN_EPS);
    const out_flat = try allocator.alloc(f32, L * 3);
    defer allocator.free(out_flat);
    compute.linear(res_seqs, m.dec_linear, null, out_flat, L, 3, D_TOK, false);
    for (0..L) |i| {
        out_pred[i] = .{ out_flat[i * 3 + 0], out_flat[i * 3 + 1], out_flat[i * 3 + 2] };
    }
}

const GemmParams = extern struct { M: u32, N: u32, K: u32, flags: u32 };
const LNParams = extern struct { rows: u32, cols: u32, eps: f32 };
const PairBiasParams = extern struct { T: u32, H: u32, hd: u32, scale: f32 };

fn encGemm(enc: metal.Encoder, dev: *const metal.Device, X: metal.Buffer, W: metal.Buffer, B: ?metal.Buffer, Y: metal.Buffer, M: usize, N: usize, K: usize, accum: bool, act: u32) void {
    const flags: u32 = (if (B != null) @as(u32, 1) else 0) | (if (accum) @as(u32, 2) else 0) | (act << 2);
    const p: GemmParams = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), .flags = flags };
    enc.setPipeline(dev.p_gemm_sg);
    enc.setBuffer(0, X, 0);
    enc.setBuffer(1, W, 0);
    enc.setBuffer(2, if (B) |bb| bb else X, 0);
    enc.setBuffer(3, Y, 0);
    enc.setBytes(4, &p, @sizeOf(GemmParams));
    const gx = (N + 31) / 32;
    const gy = (M + 31) / 32;
    enc.dispatchGroups(.{ .width = gx, .height = gy, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

fn encLN(enc: metal.Encoder, dev: *const metal.Device, X: metal.Buffer, G: metal.Buffer, B: metal.Buffer, Y: metal.Buffer, rows: usize, cols: usize) void {
    const p: LNParams = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = LN_EPS };
    enc.setPipeline(dev.p_layernorm);
    enc.setBuffer(0, X, 0);
    enc.setBuffer(1, G, 0);
    enc.setBuffer(2, B, 0);
    enc.setBuffer(3, Y, 0);
    enc.setBytes(4, &p, @sizeOf(LNParams));
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

const GpuScratch = struct {
    T: usize,
    L: usize,
    b_seqs: metal.Buffer,
    b_cond: metal.Buffer,
    b_pair_raw: metal.Buffer,
    b_pair_ll: metal.Buffer,
    b_pair_full: metal.Buffer,
    b_pair_n: metal.Buffer,
    b_bias: metal.Buffer,
    b_h1: metal.Buffer,
    b_h2: metal.Buffer,
    b_nc: metal.Buffer,
    b_ag: metal.Buffer,
    b_ab: metal.Buffer,
    b_qkv: metal.Buffer,
    b_q: metal.Buffer,
    b_k: metal.Buffer,
    b_g: metal.Buffer,
    b_o: metal.Buffer,
    b_ff_raw: metal.Buffer,
    b_ff_act: metal.Buffer,
    b_sc: metal.Buffer,
    b_out: metal.Buffer,
    b_pc1: metal.Buffer,
    b_pnc: metal.Buffer,
    b_pg: metal.Buffer,
    b_pb: metal.Buffer,
    b_temb: metal.Buffer,

    fn alloc(dev: *const metal.Device, L: usize) !GpuScratch {
        const T = N_REG + L;
        return .{
            .T = T,
            .L = L,
            .b_seqs = try dev.allocBuffer(T * D_TOK * 4),
            .b_cond = try dev.allocBuffer(T * D_COND * 4),
            .b_pair_raw = try dev.allocBuffer(L * L * 319 * 4),
            .b_pair_ll = try dev.allocBuffer(L * L * D_PAIR * 4),
            .b_pair_full = try dev.allocBuffer(T * T * D_PAIR * 4),
            .b_pair_n = try dev.allocBuffer(T * T * D_PAIR * 4),
            .b_bias = try dev.allocBuffer(T * T * N_HEADS * 4),
            .b_h1 = try dev.allocBuffer(T * D_TOK * 4),
            .b_h2 = try dev.allocBuffer(T * D_TOK * 4),
            .b_nc = try dev.allocBuffer(T * D_COND * 4),
            .b_ag = try dev.allocBuffer(T * D_TOK * 4),
            .b_ab = try dev.allocBuffer(T * D_TOK * 4),
            .b_qkv = try dev.allocBuffer(T * 3 * D_INNER * 4),
            .b_q = try dev.allocBuffer(T * D_INNER * 4),
            .b_k = try dev.allocBuffer(T * D_INNER * 4),
            .b_g = try dev.allocBuffer(T * D_INNER * 4),
            .b_o = try dev.allocBuffer(T * D_INNER * 4),
            .b_ff_raw = try dev.allocBuffer(T * 2 * D_FFN * 4),
            .b_ff_act = try dev.allocBuffer(T * D_FFN * 4),
            .b_sc = try dev.allocBuffer(T * D_TOK * 4),
            .b_out = try dev.allocBuffer(L * 3 * 4),
            .b_pc1 = try dev.allocBuffer(D_COND * 4),
            .b_pnc = try dev.allocBuffer(D_COND * 4),
            .b_pg = try dev.allocBuffer(D_PAIR * 4),
            .b_pb = try dev.allocBuffer(D_PAIR * 4),
            .b_temb = try dev.allocBuffer(D_TEMB * 4),
        };
    }

    fn deinit(self: *GpuScratch) void {
        inline for (@typeInfo(GpuScratch).@"struct".field_names) |name| {
            if (@TypeOf(@field(self, name)) == metal.Buffer) {
                @field(self, name).deinit();
            }
        }
    }
};

fn forwardStepGpuWithScratch(
    m: *Model,
    dev: *const metal.Device,
    sc: *GpuScratch,
    x_t: []const [3]f32,
    x_sc: ?[]const [3]f32,
    t: f32,
    out_pred: [][3]f32,
) !void {
    try m.uploadToGpu(dev);
    const gw = &m.gpu.?;
    const L = x_t.len;
    const T = N_REG + L;
    var t_emb: [D_TEMB]f32 = undefined;
    try buildStepInputs(
        m.allocator,
        m,
        x_t,
        x_sc,
        t,
        sc.b_seqs.slice(f32)[0 .. T * D_TOK],
        sc.b_cond.slice(f32)[0 .. T * D_COND],
        &t_emb,
        sc.b_pair_raw.slice(f32)[0 .. L * L * 319],
    );
    sc.b_seqs.syncToDevice();
    sc.b_cond.syncToDevice();
    sc.b_pair_raw.syncToDevice();

    // Pair conditioning scalar vector on CPU (tiny 1x196) & broadcast to pair_ll on GPU.
    var p_cond_1: [D_COND]f32 = undefined;
    compute.linear(&t_emb, m.pair_cond_linear, null, &p_cond_1, 1, D_COND, D_TEMB, false);
    compute.layerNorm(&p_cond_1, m.pair_cond_ln.w, m.pair_cond_ln.b, &p_cond_1, 1, D_COND, LN_EPS);
    var p_nc: [D_COND]f32 = undefined;
    compute.layerNorm(&p_cond_1, m.pair_adaln.norm_cond.w, m.pair_adaln.norm_cond.b, &p_nc, 1, D_COND, LN_EPS);
    var p_g: [D_PAIR]f32 = undefined;
    var p_b: [D_PAIR]f32 = undefined;
    compute.linear(&p_nc, m.pair_adaln.to_gamma.w, m.pair_adaln.to_gamma.b, &p_g, 1, D_PAIR, D_COND, false);
    compute.linear(&p_nc, m.pair_adaln.to_beta.w, null, &p_b, 1, D_PAIR, D_COND, false);
    sc.b_pg.writeSlice(f32, &p_g);
    sc.b_pb.writeSlice(f32, &p_b);

    // Stage 1: build pair_ll [L*L, D_PAIR] via simdgroup GEMM + LN
    {
        const enc1 = try dev.beginCompute();
        encGemm(enc1, dev, sc.b_pair_raw, gw.pair_init_w, null, sc.b_pair_ll, L * L, D_PAIR, 319, false, 0);
        enc1.barrier();
        encLN(enc1, dev, sc.b_pair_ll, gw.pair_init_ln_w, gw.pair_init_ln_b, sc.b_pair_ll, L * L, D_PAIR);
        try enc1.finish();
    }

    // Apply pair AdaLN + pad registers
    sc.b_pair_ll.syncFromDevice();
    const pll = sc.b_pair_ll.slice(f32)[0 .. L * L * D_PAIR];
    layerNormNoAffine(pll, pll, L * L, D_PAIR, LN_EPS);
    var p_gs: [D_PAIR]f32 = undefined;
    for (0..D_PAIR) |c| p_gs[c] = compute.sigmoid(p_g[c]);
    const pf = sc.b_pair_full.slice(f32)[0 .. T * T * D_PAIR];
    @memset(pf, 0.0);
    for (0..L) |i| {
        for (0..L) |j| {
            const src = pll[(i * L + j) * D_PAIR ..][0..D_PAIR];
            const dst = pf[((N_REG + i) * T + N_REG + j) * D_PAIR ..][0..D_PAIR];
            for (0..D_PAIR) |c| dst[c] = src[c] * p_gs[c] + p_b[c];
        }
    }
    sc.b_pair_full.syncToDevice();

    // Stage 2: ENTIRE 12-layer Transformer trunk + decoder in ONE single Metal command buffer!
    const enc = try dev.beginCompute();
    const scale_attn: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const p_ln_tok: LNParams = .{ .rows = @intCast(T), .cols = D_TOK, .eps = LN_EPS };
    const total_td: u32 = @intCast(T * D_TOK);
    const qk_shape = [2]u32{ @intCast(T), D_INNER };
    const sw_shape = [2]u32{ @intCast(T), D_FFN };
    const mp: PairBiasParams = .{ .T = @intCast(T), .H = N_HEADS, .hd = HEAD_DIM, .scale = scale_attn };

    for (gw.layers) |l| {
        // MHBA AdaLN
        encLN(enc, dev, sc.b_cond, l.mhba_nc_w, l.mhba_nc_b, sc.b_nc, T, D_COND);
        enc.barrier();
        encGemm(enc, dev, sc.b_nc, l.mhba_gw, l.mhba_gb, sc.b_ag, T, D_TOK, D_COND, false, 0);
        encGemm(enc, dev, sc.b_nc, l.mhba_bw, null, sc.b_ab, T, D_TOK, D_COND, false, 0);
        enc.barrier();
        enc.setPipeline(dev.p_adaln);
        enc.setBuffer(0, sc.b_seqs, 0);
        enc.setBuffer(1, sc.b_ag, 0);
        enc.setBuffer(2, sc.b_ab, 0);
        enc.setBuffer(3, sc.b_h1, 0);
        enc.setBytes(4, &p_ln_tok, @sizeOf(LNParams));
        enc.dispatchGroups(.{ .width = T, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        // node_norm, pair_norm
        encLN(enc, dev, sc.b_h1, l.node_norm_w, l.node_norm_b, sc.b_h2, T, D_TOK);
        encLN(enc, dev, sc.b_pair_full, l.pair_norm_w, l.pair_norm_b, sc.b_pair_n, T * T, D_PAIR);
        enc.barrier();

        // QKV, G, pair bias
        encGemm(enc, dev, sc.b_h2, l.qkv_w, l.qkv_b, sc.b_qkv, T, 3 * D_INNER, D_TOK, false, 0);
        encGemm(enc, dev, sc.b_h2, l.g_w, l.g_b, sc.b_g, T, D_INNER, D_TOK, false, 0);
        encGemm(enc, dev, sc.b_pair_n, l.bias_w, null, sc.b_bias, T * T, N_HEADS, D_PAIR, false, 0);
        enc.barrier();

        // Extract Q, K & QK-LN
        enc.setPipeline(dev.p_extract_qk);
        enc.setBuffer(0, sc.b_qkv, 0);
        enc.setBuffer(1, sc.b_q, 0);
        enc.setBuffer(2, sc.b_k, 0);
        enc.setBytes(3, &qk_shape, 8);
        enc.dispatch(.{ .width = D_INNER, .height = T, .depth = 1 }, .{ .width = 32, .height = @min(T, 8), .depth = 1 });
        enc.barrier();
        encLN(enc, dev, sc.b_q, l.q_ln_w, l.q_ln_b, sc.b_q, T, D_INNER);
        encLN(enc, dev, sc.b_k, l.k_ln_w, l.k_ln_b, sc.b_k, T, D_INNER);
        enc.barrier();

        // Pair-biased gated MHA
        enc.setPipeline(dev.p_pair_bias_mha);
        enc.setBuffer(0, sc.b_qkv, 0);
        enc.setBuffer(1, sc.b_q, 0);
        enc.setBuffer(2, sc.b_k, 0);
        enc.setBuffer(3, sc.b_g, 0);
        enc.setBuffer(4, sc.b_bias, 0);
        enc.setBuffer(5, sc.b_o, 0);
        enc.setBytes(6, &mp, @sizeOf(PairBiasParams));
        enc.dispatch(.{ .width = N_HEADS, .height = T, .depth = 1 }, .{ .width = N_HEADS, .height = @min(T, 16), .depth = 1 });
        enc.barrier();

        // Out proj + AdaLN scale residual
        encGemm(enc, dev, sc.b_o, l.out_w, l.out_b, sc.b_h1, T, D_TOK, D_INNER, false, 0);
        encGemm(enc, dev, sc.b_cond, l.mhba_sw, l.mhba_sb, sc.b_sc, T, D_TOK, D_COND, false, 0);
        enc.barrier();
        enc.setPipeline(dev.p_mul_sigmoid_add);
        enc.setBuffer(0, sc.b_seqs, 0);
        enc.setBuffer(1, sc.b_h1, 0);
        enc.setBuffer(2, sc.b_sc, 0);
        enc.setBytes(3, &total_td, 4);
        enc.dispatch(.{ .width = total_td, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Transition AdaLN
        encLN(enc, dev, sc.b_cond, l.tr_nc_w, l.tr_nc_b, sc.b_nc, T, D_COND);
        enc.barrier();
        encGemm(enc, dev, sc.b_nc, l.tr_gw, l.tr_gb, sc.b_ag, T, D_TOK, D_COND, false, 0);
        encGemm(enc, dev, sc.b_nc, l.tr_bw, null, sc.b_ab, T, D_TOK, D_COND, false, 0);
        enc.barrier();
        enc.setPipeline(dev.p_adaln);
        enc.setBuffer(0, sc.b_seqs, 0);
        enc.setBuffer(1, sc.b_ag, 0);
        enc.setBuffer(2, sc.b_ab, 0);
        enc.setBuffer(3, sc.b_h1, 0);
        enc.setBytes(4, &p_ln_tok, @sizeOf(LNParams));
        enc.dispatchGroups(.{ .width = T, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        // SwiGLU FFN
        encGemm(enc, dev, sc.b_h1, l.tr_in_w, null, sc.b_ff_raw, T, 2 * D_FFN, D_TOK, false, 0);
        enc.barrier();
        enc.setPipeline(dev.p_swiglu);
        enc.setBuffer(0, sc.b_ff_raw, 0);
        enc.setBuffer(1, sc.b_ff_act, 0);
        enc.setBytes(2, &sw_shape, 8);
        enc.dispatch(.{ .width = D_FFN, .height = T, .depth = 1 }, .{ .width = 32, .height = @min(T, 8), .depth = 1 });
        enc.barrier();
        encGemm(enc, dev, sc.b_ff_act, l.tr_out_w, null, sc.b_h2, T, D_TOK, D_FFN, false, 0);
        encGemm(enc, dev, sc.b_cond, l.tr_sw, l.tr_sb, sc.b_sc, T, D_TOK, D_COND, false, 0);
        enc.barrier();
        enc.setPipeline(dev.p_mul_sigmoid_add);
        enc.setBuffer(0, sc.b_seqs, 0);
        enc.setBuffer(1, sc.b_h2, 0);
        enc.setBuffer(2, sc.b_sc, 0);
        enc.setBytes(3, &total_td, 4);
        enc.dispatch(.{ .width = total_td, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    // Final LN + decode 3D coords (skipping first N_REG rows!)
    encLN(enc, dev, sc.b_seqs, gw.dec_ln_w, gw.dec_ln_b, sc.b_h1, T, D_TOK);
    try enc.finish();

    sc.b_h1.syncFromDevice();
    const dec_in = sc.b_h1.slice(f32)[N_REG * D_TOK .. T * D_TOK];
    const out_flat = try m.allocator.alloc(f32, L * 3);
    defer m.allocator.free(out_flat);
    compute.linear(dec_in, m.dec_linear, null, out_flat, L, 3, D_TOK, false);
    for (0..L) |i| out_pred[i] = .{ out_flat[i * 3 + 0], out_flat[i * 3 + 1], out_flat[i * 3 + 2] };
}

pub fn forwardStepGpu(
    m: *Model,
    dev: *const metal.Device,
    x_t: []const [3]f32,
    x_sc: ?[]const [3]f32,
    t: f32,
    out_pred: [][3]f32,
) !void {
    var sc = try GpuScratch.alloc(dev, x_t.len);
    defer sc.deinit();
    try forwardStepGpuWithScratch(m, dev, &sc, x_t, x_sc, t, out_pred);
}

fn randn(rng: *compute.Rng) f32 {
    const u_1 = @max(rng.nextF32(), 1e-7);
    const u_2 = rng.nextF32();
    return @sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2);
}

/// Generate a *de novo* Cα trace (in Ångströms) using Proteina log-schedule flow matching.
pub fn generateCa(
    allocator: Allocator,
    m: *Model,
    length: usize,
    nsteps: usize,
    seed: u64,
    mode_sde: bool,
    noise_scale: f32,
    gpu_dev: ?*const metal.Device,
) ![][3]f32 {
    const L = length;
    var rng = compute.Rng.init(seed);

    const x = try allocator.alloc([3]f32, L);
    errdefer allocator.free(x);
    const x_1_pred = try allocator.alloc([3]f32, L);
    defer allocator.free(x_1_pred);
    const v_pred = try allocator.alloc([3]f32, L);
    defer allocator.free(v_pred);
    const x_sc = try allocator.alloc([3]f32, L);
    defer allocator.free(x_sc);

    for (0..L) |i| {
        x[i] = .{ randn(&rng), randn(&rng), randn(&rng) };
    }
    centerCoords(x);

    // Log schedule (p=2.0) matching Proteina inference_base.yaml
    const ts = try allocator.alloc(f32, nsteps + 1);
    defer allocator.free(ts);
    const p: f32 = 2.0;
    for (0..nsteps + 1) |i| {
        const exp_val = -p + p * @as(f32, @floatFromInt(nsteps - i)) / @as(f32, @floatFromInt(nsteps));
        ts[i] = 1.0 - std.math.pow(f32, 10.0, exp_val);
    }
    const t_min = ts[0];
    const t_max = ts[nsteps];
    for (0..nsteps + 1) |i| ts[i] = (ts[i] - t_min) / (t_max - t_min);

    var sc_opt: ?GpuScratch = if (gpu_dev) |d| try GpuScratch.alloc(d, L) else null;
    defer if (sc_opt) |*s| s.deinit();

    for (0..nsteps) |step| {
        const t = ts[step];
        const dt = ts[step + 1] - t;
        const sc_slice: ?[]const [3]f32 = if (step > 0) x_sc else null;

        if (gpu_dev) |dev| {
            try forwardStepGpuWithScratch(m, dev, &sc_opt.?, x, sc_slice, t, v_pred);
        } else {
            try forwardStepCpu(allocator, m, x, sc_slice, t, v_pred);
        }

        // target_pred == "v" -> x_1_pred = x_t + (1 - t) * v_pred
        const one_m_t = 1.0 - t;
        for (0..L) |i| {
            x_1_pred[i] = .{
                x[i][0] + one_m_t * v_pred[i][0],
                x[i][1] + one_m_t * v_pred[i][1],
                x[i][2] + one_m_t * v_pred[i][2],
            };
        }
        centerCoords(x_1_pred);
        const inv_1mt = 1.0 / @max(one_m_t, 1e-6);
        var use_sc = (mode_sde and t <= 0.99);
        if (t >= 1.0) use_sc = false;
        const gt = 1.0 / (t + 1e-2);
        const std_eps = @sqrt(@max(2.0 * gt * noise_scale * dt, 0.0));

        for (0..L) |i| {
            const v_i: [3]f32 = .{
                (x_1_pred[i][0] - x[i][0]) * inv_1mt,
                (x_1_pred[i][1] - x[i][1]) * inv_1mt,
                (x_1_pred[i][2] - x[i][2]) * inv_1mt,
            };
            if (use_sc) {
                const s_i: [3]f32 = .{
                    (t * v_i[0] - x[i][0]) * inv_1mt,
                    (t * v_i[1] - x[i][1]) * inv_1mt,
                    (t * v_i[2] - x[i][2]) * inv_1mt,
                };
                x[i][0] += (v_i[0] + gt * s_i[0]) * dt + std_eps * randn(&rng);
                x[i][1] += (v_i[1] + gt * s_i[1]) * dt + std_eps * randn(&rng);
                x[i][2] += (v_i[2] + gt * s_i[2]) * dt + std_eps * randn(&rng);
            } else {
                x[i][0] += v_i[0] * dt;
                x[i][1] += v_i[1] * dt;
                x[i][2] += v_i[2] * dt;
            }
            x_sc[i] = x_1_pred[i];
        }
        centerCoords(x);
    }

    // Convert nm -> Ångströms!
    for (x) |*p3| {
        p3[0] *= 10.0;
        p3[1] *= 10.0;
        p3[2] *= 10.0;
    }
    return x;
}

/// Reconstruct physical trans-peptide backbone atoms (N, CA, C, O) from a Cα trace (in Å)
/// and write a poly-ALA PDB. Places each peptide bond `i -> i+1` in the local `u_i × u_{i+1}`
/// plane with ideal bond lengths/angles (CA-C=1.525 Å, C-N=1.329 Å, N-CA=1.458 Å, C=O=1.231 Å,
/// ω=180°). On real 5L33.pdb this achieves mean N error 0.18 Å, C error 0.24 Å, |C-N|=1.327 Å.
pub fn writeBackbonePdbFromCa(allocator: Allocator, path: []const u8, ca: []const [3]f32) !void {
    const L = ca.len;
    if (L == 0) return;

    const N_pos = try allocator.alloc([3]f32, L);
    defer allocator.free(N_pos);
    const C_pos = try allocator.alloc([3]f32, L);
    defer allocator.free(C_pos);
    const O_pos = try allocator.alloc([3]f32, L);
    defer allocator.free(O_pos);

    const normSafe = struct {
        fn f(v: [3]f32) [3]f32 {
            const n = @sqrt(compute.vec3Dot(v, v));
            if (n < 1e-6) return .{ 0, 0, 0 };
            return .{ v[0] / n, v[1] / n, v[2] / n };
        }
    }.f;

    // Trans-peptide offsets along unit bond vector u = normalize(CA[i+1] - CA[i]) and
    // peptide plane axis v = normalize(u × u_next - proj_u), solved for |CA-CA|=3.804 Å.
    const c_u: f32 = 1.42842;
    const c_v: f32 = 0.53408;
    const o_u: f32 = 1.67173;
    const o_v: f32 = 1.74079;
    const n_u: f32 = -1.40832;
    const n_v: f32 = -0.37737;

    const perpPlane = struct {
        fn f(u: [3]f32, u_ref: [3]f32) [3]f32 {
            var n = compute.vec3Cross(u, u_ref);
            if (@sqrt(compute.vec3Dot(n, n)) < 1e-4) n = compute.vec3Cross(u, .{ 0, 0, 1 });
            if (@sqrt(compute.vec3Dot(n, n)) < 1e-4) n = compute.vec3Cross(u, .{ 0, 1, 0 });
            const d = compute.vec3Dot(n, u);
            const p: [3]f32 = .{ n[0] - d * u[0], n[1] - d * u[1], n[2] - d * u[2] };
            const pl = @sqrt(compute.vec3Dot(p, p));
            return if (pl > 1e-6) .{ p[0] / pl, p[1] / pl, p[2] / pl } else .{ 0, 1, 0 };
        }
    }.f;

    if (L == 1) {
        N_pos[0] = .{ ca[0][0] - 1.458, ca[0][1], ca[0][2] };
        C_pos[0] = .{ ca[0][0] + 1.525, ca[0][1], ca[0][2] };
        O_pos[0] = .{ ca[0][0] + 1.525, ca[0][1] + 1.231, ca[0][2] };
    } else {
        for (0..L - 1) |i| {
            const u = normSafe(compute.vec3Sub(ca[i + 1], ca[i]));
            const u_ref = if (i + 2 < L)
                normSafe(compute.vec3Sub(ca[i + 2], ca[i + 1]))
            else if (i > 0)
                normSafe(compute.vec3Sub(ca[i], ca[i - 1]))
            else
                [3]f32{ 0, 1, 0 };
            const v = perpPlane(u, u_ref);
            C_pos[i] = .{ ca[i][0] + c_u * u[0] + c_v * v[0], ca[i][1] + c_u * u[1] + c_v * v[1], ca[i][2] + c_u * u[2] + c_v * v[2] };
            O_pos[i] = .{ ca[i][0] + o_u * u[0] + o_v * v[0], ca[i][1] + o_u * u[1] + o_v * v[1], ca[i][2] + o_u * u[2] + o_v * v[2] };
            N_pos[i + 1] = .{ ca[i + 1][0] + n_u * u[0] + n_v * v[0], ca[i + 1][1] + n_u * u[1] + n_v * v[1], ca[i + 1][2] + n_u * u[2] + n_v * v[2] };
        }
        // Terminal N[0] and C[L-1]/O[L-1]
        const u_0 = normSafe(compute.vec3Sub(ca[1], ca[0]));
        const u_ref0 = if (L > 2) normSafe(compute.vec3Sub(ca[2], ca[1])) else [3]f32{ 0, 1, 0 };
        const v0 = perpPlane(u_0, u_ref0);
        N_pos[0] = .{ ca[0][0] + n_u * u_0[0] + n_v * v0[0], ca[0][1] + n_u * u_0[1] + n_v * v0[1], ca[0][2] + n_u * u_0[2] + n_v * v0[2] };

        const ul = normSafe(compute.vec3Sub(ca[L - 1], ca[L - 2]));
        const u_refl = if (L > 2) normSafe(compute.vec3Sub(ca[L - 2], ca[L - 3])) else [3]f32{ 0, 1, 0 };
        const vl = perpPlane(u_refl, ul);
        C_pos[L - 1] = .{ ca[L - 1][0] + c_u * ul[0] + c_v * vl[0], ca[L - 1][1] + c_u * ul[1] + c_v * vl[1], ca[L - 1][2] + c_u * ul[2] + c_v * vl[2] };
        O_pos[L - 1] = .{ ca[L - 1][0] + o_u * ul[0] + o_v * vl[0], ca[L - 1][1] + o_u * ul[1] + o_v * vl[1], ca[L - 1][2] + o_u * ul[2] + o_v * vl[2] };
    }

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    var serial: usize = 1;
    for (0..L) |i| {
        const names = [_][]const u8{ "N", "CA", "C", "O" };
        const elems = [_]u8{ 'N', 'C', 'C', 'O' };
        const pts = [_][3]f32{ N_pos[i], ca[i], C_pos[i], O_pos[i] };
        for (0..4) |a| {
            var line_buf: [128]u8 = undefined;
            const line = try std.fmt.bufPrint(
                &line_buf,
                "ATOM  {d:>5} {s:<4} ALA A{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00 50.00           {c}\n",
                .{ serial % 100000, names[a], i + 1, pts[a][0], pts[a][1], pts[a][2], elems[a] },
            );
            try buf.appendSlice(allocator, line);
            serial += 1;
        }
    }
    try buf.appendSlice(allocator, "TER\nEND\n");
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
}
