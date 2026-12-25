//! Pure-Zig + Apple Metal implementation of Meta ESM-IF1 (`esm_if1_gvp4_t16_142M_UR50`).
//!
//! Architecture matches official `facebookresearch/esm` `GVPTransformerModel`:
//!   - `GVPGraphEmbedding`: 30-kNN on CA, 16-bin RBF (0..20 Å), 16-d sinusoidal relative pos,
//!     16-bin confidence RBF (0..1), node (7,3) -> (1024,256), edge (34,1) -> (32,1).
//!   - 4-layer `GVPEncoder`: `GVPConvLayer` (3 message GVPs, 2 FFN GVPs, vector_gate=True,
//!     mean aggregation, LayerNorm eps=1e-4).
//!   - `GVPTransformerEncoder`: sums token embed (*sqrt(512)), dihedral embed (unbiased Normalize),
//!     local-frame GVP output (1792->512), confidence embed, local-frame input features (15->512),
//!     plus fairseq sinusoidal positional embeddings, then 8 Pre-LN Transformer encoder layers + final LN.
//!   - `TransformerDecoder`: 8 Pre-LN causal + cross-attention Transformer decoder layers + final LN
//!     + output projection `[35, 512]` (no bias).

const std = @import("std");
const Allocator = std.mem.Allocator;
const safetensors = @import("safetensors.zig");
const structure = @import("structure.zig");
const compute = @import("compute.zig");
const metal = @import("gpu.zig");

pub const alphabet_toks = [_][]const u8{
    "<null_0>", "<pad>",  "<eos>", "<unk>",
    "L",        "A",      "G",     "V",
    "S",        "E",      "R",     "T",
    "I",        "D",      "P",     "K",
    "Q",        "N",      "F",     "Y",
    "M",        "H",      "W",     "C",
    "X",        "B",      "U",     "Z",
    "O",        ".",      "-",     "<null_1>",
    "<mask>",   "<cath>", "<af2>",
};

pub const VOCAB = 35;
pub const PAD_IDX: u32 = 1;
pub const EOS_IDX: u32 = 2;
pub const UNK_IDX: u32 = 3;
pub const MASK_IDX: u32 = 32;
pub const CATH_IDX: u32 = 33;

const D_MODEL = 512;
const FFN_DIM = 2048;
const N_HEADS = 8;
const HEAD_DIM = 64;
const GVP_S = 1024;
const GVP_V = 256;
const GVP_ES = 32;
const GVP_EV = 1;
const GVP_EPS: f32 = 1e-4;
const LN_EPS: f32 = 1e-5;
const NORM_EPS: f32 = 1e-6;
const TOP_K: usize = 30;
const EMBED_SCALE: f32 = 22.627416997969522; // sqrt(512)

pub fn aa1ToEsmIdx(ch: u8) u32 {
    const up = std.ascii.toUpper(ch);
    return switch (up) {
        'L' => 4,
        'A' => 5,
        'G' => 6,
        'V' => 7,
        'S' => 8,
        'E' => 9,
        'R' => 10,
        'T' => 11,
        'I' => 12,
        'D' => 13,
        'P' => 14,
        'K' => 15,
        'Q' => 16,
        'N' => 17,
        'F' => 18,
        'Y' => 19,
        'M' => 20,
        'H' => 21,
        'W' => 22,
        'C' => 23,
        'X' => 24,
        else => UNK_IDX,
    };
}

pub fn esmIdxToAa1(idx: u32) u8 {
    return switch (idx) {
        4 => 'L',
        5 => 'A',
        6 => 'G',
        7 => 'V',
        8 => 'S',
        9 => 'E',
        10 => 'R',
        11 => 'T',
        12 => 'I',
        13 => 'D',
        14 => 'P',
        15 => 'K',
        16 => 'Q',
        17 => 'N',
        18 => 'F',
        19 => 'Y',
        20 => 'M',
        21 => 'H',
        22 => 'W',
        23 => 'C',
        else => 'X',
    };
}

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

const GvpW = struct {
    si: usize,
    vi: usize,
    so: usize,
    vo: usize,
    h_dim: usize,
    wh: []const f32, // [h_dim, vi]
    ws: LinearW, // [so, si + h_dim]
    wv: ?[]const f32, // [vo, h_dim]
    wg: ?LinearW, // [vo, so] if vector_gate
    has_scalar_act: bool,
    has_vector_act: bool,
};

const GvpLayerW = struct {
    msg: [3]GvpW,
    ff: [2]GvpW,
    norm0: NormW,
    norm1: NormW,
};

const AttnW = struct {
    q: LinearW,
    k: LinearW,
    v: LinearW,
    out: LinearW,
};

const EncLayerW = struct {
    self_attn: AttnW,
    self_attn_ln: NormW,
    fc1: LinearW,
    fc2: LinearW,
    final_ln: NormW,
};

const DecLayerW = struct {
    self_attn: AttnW,
    self_attn_ln: NormW,
    enc_attn: AttnW,
    enc_attn_ln: NormW,
    fc1: LinearW,
    fc2: LinearW,
    final_ln: NormW,
};

const AttnGpu = struct {
    qw: metal.Buffer,
    qb: metal.Buffer,
    kw: metal.Buffer,
    kb: metal.Buffer,
    vw: metal.Buffer,
    vb: metal.Buffer,
    ow: metal.Buffer,
    ob: metal.Buffer,

    fn upload(dev: *const metal.Device, a: AttnW) !AttnGpu {
        return .{
            .qw = try dev.uploadF32(a.q.w),
            .qb = try dev.uploadF32(a.q.b.?),
            .kw = try dev.uploadF32(a.k.w),
            .kb = try dev.uploadF32(a.k.b.?),
            .vw = try dev.uploadF32(a.v.w),
            .vb = try dev.uploadF32(a.v.b.?),
            .ow = try dev.uploadF32(a.out.w),
            .ob = try dev.uploadF32(a.out.b.?),
        };
    }

    fn deinit(self: *AttnGpu) void {
        self.qw.deinit();
        self.qb.deinit();
        self.kw.deinit();
        self.kb.deinit();
        self.vw.deinit();
        self.vb.deinit();
        self.ow.deinit();
        self.ob.deinit();
    }
};

const EncLayerGpu = struct {
    sa: AttnGpu,
    sa_ln_w: metal.Buffer,
    sa_ln_b: metal.Buffer,
    fc1_w: metal.Buffer,
    fc1_b: metal.Buffer,
    fc2_w: metal.Buffer,
    fc2_b: metal.Buffer,
    fin_ln_w: metal.Buffer,
    fin_ln_b: metal.Buffer,

    fn upload(dev: *const metal.Device, l: EncLayerW) !EncLayerGpu {
        return .{
            .sa = try AttnGpu.upload(dev, l.self_attn),
            .sa_ln_w = try dev.uploadF32(l.self_attn_ln.w),
            .sa_ln_b = try dev.uploadF32(l.self_attn_ln.b),
            .fc1_w = try dev.uploadF32(l.fc1.w),
            .fc1_b = try dev.uploadF32(l.fc1.b.?),
            .fc2_w = try dev.uploadF32(l.fc2.w),
            .fc2_b = try dev.uploadF32(l.fc2.b.?),
            .fin_ln_w = try dev.uploadF32(l.final_ln.w),
            .fin_ln_b = try dev.uploadF32(l.final_ln.b),
        };
    }

    fn deinit(self: *EncLayerGpu) void {
        self.sa.deinit();
        self.sa_ln_w.deinit();
        self.sa_ln_b.deinit();
        self.fc1_w.deinit();
        self.fc1_b.deinit();
        self.fc2_w.deinit();
        self.fc2_b.deinit();
        self.fin_ln_w.deinit();
        self.fin_ln_b.deinit();
    }
};

const DecLayerGpu = struct {
    sa: AttnGpu,
    sa_ln_w: metal.Buffer,
    sa_ln_b: metal.Buffer,
    ea: AttnGpu,
    ea_ln_w: metal.Buffer,
    ea_ln_b: metal.Buffer,
    fc1_w: metal.Buffer,
    fc1_b: metal.Buffer,
    fc2_w: metal.Buffer,
    fc2_b: metal.Buffer,
    fin_ln_w: metal.Buffer,
    fin_ln_b: metal.Buffer,

    fn upload(dev: *const metal.Device, l: DecLayerW) !DecLayerGpu {
        return .{
            .sa = try AttnGpu.upload(dev, l.self_attn),
            .sa_ln_w = try dev.uploadF32(l.self_attn_ln.w),
            .sa_ln_b = try dev.uploadF32(l.self_attn_ln.b),
            .ea = try AttnGpu.upload(dev, l.enc_attn),
            .ea_ln_w = try dev.uploadF32(l.enc_attn_ln.w),
            .ea_ln_b = try dev.uploadF32(l.enc_attn_ln.b),
            .fc1_w = try dev.uploadF32(l.fc1.w),
            .fc1_b = try dev.uploadF32(l.fc1.b.?),
            .fc2_w = try dev.uploadF32(l.fc2.w),
            .fc2_b = try dev.uploadF32(l.fc2.b.?),
            .fin_ln_w = try dev.uploadF32(l.final_ln.w),
            .fin_ln_b = try dev.uploadF32(l.final_ln.b),
        };
    }

    fn deinit(self: *DecLayerGpu) void {
        self.sa.deinit();
        self.sa_ln_w.deinit();
        self.sa_ln_b.deinit();
        self.ea.deinit();
        self.ea_ln_w.deinit();
        self.ea_ln_b.deinit();
        self.fc1_w.deinit();
        self.fc1_b.deinit();
        self.fc2_w.deinit();
        self.fc2_b.deinit();
        self.fin_ln_w.deinit();
        self.fin_ln_b.deinit();
    }
};

const GvpGpu = struct {
    si: usize,
    vi: usize,
    so: usize,
    vo: usize,
    h_dim: usize,
    has_scalar_act: bool,
    has_vector_act: bool,
    wh: metal.Buffer,
    ws_w: metal.Buffer,
    ws_b: metal.Buffer,
    wv: ?metal.Buffer,
    wg_w: ?metal.Buffer,
    wg_b: ?metal.Buffer,

    fn upload(dev: *const metal.Device, g: GvpW) !GvpGpu {
        return .{
            .si = g.si,
            .vi = g.vi,
            .so = g.so,
            .vo = g.vo,
            .h_dim = g.h_dim,
            .has_scalar_act = g.has_scalar_act,
            .has_vector_act = g.has_vector_act,
            .wh = try dev.uploadF32(g.wh),
            .ws_w = try dev.uploadF32(g.ws.w),
            .ws_b = try dev.uploadF32(g.ws.b.?),
            .wv = if (g.wv) |w| try dev.uploadF32(w) else null,
            .wg_w = if (g.wg) |wg| try dev.uploadF32(wg.w) else null,
            .wg_b = if (g.wg) |wg| try dev.uploadF32(wg.b.?) else null,
        };
    }

    fn deinit(self: *GvpGpu) void {
        self.wh.deinit();
        self.ws_w.deinit();
        self.ws_b.deinit();
        if (self.wv) |*b| b.deinit();
        if (self.wg_w) |*b| b.deinit();
        if (self.wg_b) |*b| b.deinit();
    }
};

const GvpLayerGpu = struct {
    msg: [3]GvpGpu,
    ff: [2]GvpGpu,

    fn upload(dev: *const metal.Device, gl: GvpLayerW) !GvpLayerGpu {
        return .{
            .msg = .{
                try GvpGpu.upload(dev, gl.msg[0]),
                try GvpGpu.upload(dev, gl.msg[1]),
                try GvpGpu.upload(dev, gl.msg[2]),
            },
            .ff = .{
                try GvpGpu.upload(dev, gl.ff[0]),
                try GvpGpu.upload(dev, gl.ff[1]),
            },
        };
    }

    fn deinit(self: *GvpLayerGpu) void {
        for (&self.msg) |*g| g.deinit();
        for (&self.ff) |*g| g.deinit();
    }
};

const GpuWeights = struct {
    allocator: Allocator,
    gvp_layers: []GvpLayerGpu,
    enc_layers: []EncLayerGpu,
    enc_final_ln_w: metal.Buffer,
    enc_final_ln_b: metal.Buffer,
    dec_layers: []DecLayerGpu,
    dec_final_ln_w: metal.Buffer,
    dec_final_ln_b: metal.Buffer,
    out_proj_w: metal.Buffer,

    fn deinit(self: *GpuWeights) void {
        for (self.gvp_layers) |*l| l.deinit();
        self.allocator.free(self.gvp_layers);
        for (self.enc_layers) |*l| l.deinit();
        self.allocator.free(self.enc_layers);
        self.enc_final_ln_w.deinit();
        self.enc_final_ln_b.deinit();
        for (self.dec_layers) |*l| l.deinit();
        self.allocator.free(self.dec_layers);
        self.dec_final_ln_w.deinit();
        self.dec_final_ln_b.deinit();
        self.out_proj_w.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,
    store: safetensors.Store,
    n_gvp: usize,
    n_enc: usize,
    n_dec: usize,

    // GVP embedding
    gvp_wv: GvpW,
    gvp_wv_norm: NormW,
    gvp_we: GvpW,
    gvp_we_norm: NormW,
    gvp_embed_score: LinearW,
    gvp_layers: []GvpLayerW,

    // Transformer encoder input projections
    enc_embed_tokens: []const f32, // [35, 512]
    enc_embed_dihedral: LinearW,
    enc_dihedral_gain: []const f32,
    enc_dihedral_bias: []const f32,
    enc_embed_gvp_local: LinearW,
    enc_embed_feat_local: LinearW,
    enc_embed_scores: LinearW,
    enc_layers: []EncLayerW,
    enc_ln: NormW,

    // Transformer decoder
    dec_embed_tokens: []const f32, // [35, 512]
    dec_layers: []DecLayerW,
    dec_ln: NormW,
    dec_out_proj: []const f32, // [35, 512]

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

    fn loadGvp(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8, has_act: bool, vector_gate: bool) !GvpW {
        var buf: [160]u8 = undefined;
        const wh_n = try std.fmt.bufPrint(&buf, "{s}.wh.weight", .{prefix});
        const wh_info = store.get(wh_n) orelse return error.MissingTensor;
        const wh = try store.sliceF32(wh_n);
        const h_dim = wh_info.shape[0];
        const vi = wh_info.shape[1];

        const ws = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.ws", .{prefix}), true);
        const so = ws.out_dim;
        const si = ws.in_dim - h_dim;

        const wv_n = try std.fmt.bufPrint(&buf, "{s}.wv.weight", .{prefix});
        const wv_info = store.get(wv_n);
        const wv = if (wv_info != null) try store.sliceF32(wv_n) else null;
        const vo = if (wv_info) |inf| inf.shape[0] else 0;

        const wg = if (vector_gate and vo > 0)
            try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.wg", .{prefix}), true)
        else
            null;

        return .{
            .si = si,
            .vi = vi,
            .so = so,
            .vo = vo,
            .h_dim = h_dim,
            .wh = wh,
            .ws = ws,
            .wv = wv,
            .wg = wg,
            .has_scalar_act = has_act,
            .has_vector_act = has_act,
        };
    }

    fn loadAttn(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8) !AttnW {
        var buf: [128]u8 = undefined;
        return .{
            .q = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.q_proj", .{prefix}), true),
            .k = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.k_proj", .{prefix}), true),
            .v = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.v_proj", .{prefix}), true),
            .out = try loadLinear(store, allocator, try std.fmt.bufPrint(&buf, "{s}.out_proj", .{prefix}), true),
        };
    }

    pub fn load(allocator: Allocator, path: []const u8) !Model {
        var store = try safetensors.Store.open(allocator, path);
        errdefer store.deinit();

        const n_gvp = store.getMetaInt("gvp_num_encoder_layers", 4);
        const n_enc = store.getMetaInt("encoder_layers", 8);
        const n_dec = store.getMetaInt("decoder_layers", 8);

        const gvp_layers = try allocator.alloc(GvpLayerW, n_gvp);
        errdefer allocator.free(gvp_layers);
        for (0..n_gvp) |i| {
            var buf: [160]u8 = undefined;
            gvp_layers[i] = .{
                .msg = .{
                    try loadGvp(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.conv.message_func.0", .{i}), true, true),
                    try loadGvp(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.conv.message_func.1", .{i}), true, true),
                    try loadGvp(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.conv.message_func.2", .{i}), false, false),
                },
                .ff = .{
                    try loadGvp(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.ff_func.0", .{i}), true, true),
                    try loadGvp(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.ff_func.1", .{i}), false, false),
                },
                .norm0 = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.norm.0.scalar_norm", .{i})),
                .norm1 = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.gvp_encoder.encoder_layers.{d}.norm.1.scalar_norm", .{i})),
            };
        }

        const enc_layers = try allocator.alloc(EncLayerW, n_enc);
        errdefer allocator.free(enc_layers);
        for (0..n_enc) |i| {
            var buf: [128]u8 = undefined;
            enc_layers[i] = .{
                .self_attn = try loadAttn(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.layers.{d}.self_attn", .{i})),
                .self_attn_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.layers.{d}.self_attn_layer_norm", .{i})),
                .fc1 = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.layers.{d}.fc1", .{i}), true),
                .fc2 = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.layers.{d}.fc2", .{i}), true),
                .final_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "encoder.layers.{d}.final_layer_norm", .{i})),
            };
        }

        const dec_layers = try allocator.alloc(DecLayerW, n_dec);
        errdefer allocator.free(dec_layers);
        for (0..n_dec) |i| {
            var buf: [128]u8 = undefined;
            dec_layers[i] = .{
                .self_attn = try loadAttn(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.self_attn", .{i})),
                .self_attn_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.self_attn_layer_norm", .{i})),
                .enc_attn = try loadAttn(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.encoder_attn", .{i})),
                .enc_attn_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.encoder_attn_layer_norm", .{i})),
                .fc1 = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.fc1", .{i}), true),
                .fc2 = try loadLinear(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.fc2", .{i}), true),
                .final_ln = try loadNorm(&store, allocator, try std.fmt.bufPrint(&buf, "decoder.layers.{d}.final_layer_norm", .{i})),
            };
        }

        return .{
            .allocator = allocator,
            .store = store,
            .n_gvp = n_gvp,
            .n_enc = n_enc,
            .n_dec = n_dec,
            .gvp_wv = try loadGvp(&store, allocator, "encoder.gvp_encoder.W_v.0", false, false),
            .gvp_wv_norm = try loadNorm(&store, allocator, "encoder.gvp_encoder.W_v.1.scalar_norm"),
            .gvp_we = try loadGvp(&store, allocator, "encoder.gvp_encoder.W_e.0", false, false),
            .gvp_we_norm = try loadNorm(&store, allocator, "encoder.gvp_encoder.W_e.1.scalar_norm"),
            .gvp_embed_score = try loadLinear(&store, allocator, "encoder.gvp_encoder.embed_score", true),
            .gvp_layers = gvp_layers,
            .enc_embed_tokens = try store.sliceF32("encoder.embed_tokens.weight"),
            .enc_embed_dihedral = try loadLinear(&store, allocator, "encoder.embed_ingraham_features.node_embedding", true),
            .enc_dihedral_gain = try store.sliceF32("encoder.embed_ingraham_features.norm_nodes.gain"),
            .enc_dihedral_bias = try store.sliceF32("encoder.embed_ingraham_features.norm_nodes.bias"),
            .enc_embed_gvp_local = try loadLinear(&store, allocator, "encoder.embed_gvp_in_local_frame.0", true),
            .enc_embed_feat_local = try loadLinear(&store, allocator, "encoder.embed_features_in_local_frame.0", true),
            .enc_embed_scores = try loadLinear(&store, allocator, "encoder.embed_scores.0", true),
            .enc_layers = enc_layers,
            .enc_ln = try loadNorm(&store, allocator, "encoder.layer_norm"),
            .dec_embed_tokens = try store.sliceF32("decoder.embed_tokens.weight"),
            .dec_layers = dec_layers,
            .dec_ln = try loadNorm(&store, allocator, "decoder.layer_norm"),
            .dec_out_proj = try store.sliceF32("decoder.output_projection.seq_logits_projection.weight"),
        };
    }

    pub fn uploadToGpu(self: *Model, dev: *const metal.Device) !void {
        if (self.gpu != null) return;
        const gl = try self.allocator.alloc(GvpLayerGpu, self.n_gvp);
        for (0..self.n_gvp) |i| gl[i] = try GvpLayerGpu.upload(dev, self.gvp_layers[i]);
        const el = try self.allocator.alloc(EncLayerGpu, self.n_enc);
        for (0..self.n_enc) |i| el[i] = try EncLayerGpu.upload(dev, self.enc_layers[i]);
        const dl = try self.allocator.alloc(DecLayerGpu, self.n_dec);
        for (0..self.n_dec) |i| dl[i] = try DecLayerGpu.upload(dev, self.dec_layers[i]);
        self.gpu = .{
            .allocator = self.allocator,
            .gvp_layers = gl,
            .enc_layers = el,
            .enc_final_ln_w = try dev.uploadF32(self.enc_ln.w),
            .enc_final_ln_b = try dev.uploadF32(self.enc_ln.b),
            .dec_layers = dl,
            .dec_final_ln_w = try dev.uploadF32(self.dec_ln.w),
            .dec_final_ln_b = try dev.uploadF32(self.dec_ln.b),
            .out_proj_w = try dev.uploadF32(self.dec_out_proj),
        };
    }

    pub fn deinit(self: *Model) void {
        if (self.gpu) |*gw| gw.deinit();
        self.allocator.free(self.gvp_layers);
        self.allocator.free(self.enc_layers);
        self.allocator.free(self.dec_layers);
        self.store.deinit();
        self.* = undefined;
    }
};

// ============================================================================
// GVP Operations (CPU)
// ============================================================================

inline fn normEps(v: [3]f32, eps: f32) f32 {
    return @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + eps);
}

inline fn normalizeVec3(v: [3]f32) [3]f32 {
    const n = normEps(v, 1e-8);
    return .{ v[0] / n, v[1] / n, v[2] / n };
}

fn rbfLinspace(val: f32, v_min: f32, v_max: f32, out: *[16]f32) void {
    const std_v = (v_max - v_min) / 16.0;
    const step = (v_max - v_min) / 15.0;
    inline for (0..16) |i| {
        const mu = v_min + step * @as(f32, @floatFromInt(i));
        const z = (val - mu) / std_v;
        out[i] = @exp(-(z * z));
    }
}

/// Forward pass of a single GVP module over `N` items.
/// `s_in`: `[N, si]`, `v_in`: `[N, vi, 3]`, `s_out`: `[N, so]`, `v_out`: `[N, vo, 3]`.
fn gvpForward(
    allocator: Allocator,
    g: GvpW,
    s_in: []const f32,
    v_in: []const f32,
    s_out: []f32,
    v_out: []f32,
    N: usize,
) !void {
    const si = g.si;
    const vi = g.vi;
    const so = g.so;
    const vo = g.vo;
    const hd = g.h_dim;

    // vh = wh @ v_in^T -> [N, 3, hd]
    const v_t = try allocator.alloc(f32, N * 3 * vi);
    defer allocator.free(v_t);
    for (0..N) |n| {
        const src = v_in[n * vi * 3 ..][0 .. vi * 3];
        const dst = v_t[n * 3 * vi ..][0 .. 3 * vi];
        for (0..vi) |c| {
            dst[0 * vi + c] = src[c * 3 + 0];
            dst[1 * vi + c] = src[c * 3 + 1];
            dst[2 * vi + c] = src[c * 3 + 2];
        }
    }

    const vh = try allocator.alloc(f32, N * 3 * hd);
    defer allocator.free(vh);
    compute.linear(v_t, g.wh, null, vh, N * 3, hd, vi, false);

    // Build [s_in, norm_no_nan(vh, axis=-2, eps=GVP_EPS)] -> [N, si + hd]
    const s_cat = try allocator.alloc(f32, N * (si + hd));
    defer allocator.free(s_cat);
    for (0..N) |n| {
        const dst = s_cat[n * (si + hd) ..][0 .. si + hd];
        @memcpy(dst[0..si], s_in[n * si ..][0..si]);
        const vhn = vh[n * 3 * hd ..][0 .. 3 * hd];
        for (0..hd) |c| {
            const x = vhn[0 * hd + c];
            const y = vhn[1 * hd + c];
            const z = vhn[2 * hd + c];
            dst[si + c] = @sqrt(x * x + y * y + z * z + 1e-8);
        }
    }

    compute.linear(s_cat, g.ws.w, g.ws.b, s_out, N, so, si + hd, false);
    if (g.has_scalar_act) {
        for (s_out[0 .. N * so]) |*x| x.* = compute.relu(x.*);
    }

    if (vo > 0) {
        const v_raw = try allocator.alloc(f32, N * 3 * vo);
        defer allocator.free(v_raw);
        compute.linear(vh, g.wv.?, null, v_raw, N * 3, vo, hd, false);

        const gate = if (g.wg) |wg| blk: {
            const gb = try allocator.alloc(f32, N * vo);
            compute.linear(s_out, wg.w, wg.b, gb, N, vo, so, false);
            break :blk gb;
        } else null;
        defer if (gate) |gb| allocator.free(gb);

        for (0..N) |n| {
            const vr = v_raw[n * 3 * vo ..][0 .. 3 * vo];
            const vo_p = v_out[n * vo * 3 ..][0 .. vo * 3];
            for (0..vo) |c| {
                const vx = vr[0 * vo + c];
                const vy = vr[1 * vo + c];
                const vz = vr[2 * vo + c];
                const scale: f32 = if (g.has_vector_act) blk: {
                    const gv = if (gate) |gb| gb[n * vo + c] else @sqrt(vx * vx + vy * vy + vz * vz + 1e-8);
                    break :blk compute.sigmoid(gv);
                } else 1.0;
                vo_p[c * 3 + 0] = vx * scale;
                vo_p[c * 3 + 1] = vy * scale;
                vo_p[c * 3 + 2] = vz * scale;
            }
        }
    }
}

fn gvpLayerNorm(s: []f32, v: []f32, norm: NormW, N: usize, ns: usize, nv: usize) void {
    compute.layerNorm(s, norm.w, norm.b, s, N, ns, LN_EPS);
    if (nv == 0) return;
    for (0..N) |n| {
        const base = v[n * nv * 3 ..][0 .. nv * 3];
        var sum_sq: f32 = 0.0;
        var cnt: f32 = 0.0;
        for (0..nv) |c| {
            const x = base[c * 3 + 0];
            const y = base[c * 3 + 1];
            const z = base[c * 3 + 2];
            const vn = x * x + y * y + z * z + GVP_EPS;
            if (vn > 2.0 * GVP_EPS) {
                sum_sq += vn;
                cnt += 1.0;
            }
        }
        const inv_rms = 1.0 / @sqrt(sum_sq / (GVP_EPS + cnt) + GVP_EPS);
        for (0..nv) |c| {
            const x = base[c * 3 + 0];
            const y = base[c * 3 + 1];
            const z = base[c * 3 + 2];
            const vn = x * x + y * y + z * z + GVP_EPS;
            const m: f32 = if (vn > 2.0 * GVP_EPS) inv_rms else 0.0;
            base[c * 3 + 0] = x * m;
            base[c * 3 + 1] = y * m;
            base[c * 3 + 2] = z * m;
        }
    }
}

/// Fairseq SinusoidalPositionalEmbedding (non-interleaved: `[sin(0..255), cos(0..255)]`).
fn addSinusoidalPos(x: []f32, positions: []const u32, D: usize) void {
    const half = D / 2;
    const scale = -@log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(half - 1));
    for (positions, 0..) |pos, t| {
        if (pos == PAD_IDX) continue;
        const pf: f32 = @floatFromInt(pos);
        const row = x[t * D ..][0..D];
        for (0..half) |i| {
            const freq = @exp(@as(f32, @floatFromInt(i)) * scale);
            const ang = pf * freq;
            row[i] += @sin(ang);
            row[half + i] += @cos(ang);
        }
    }
}

fn getDihedrals(coords: []const [3][3]f32, _: []const bool, T: usize, out: []f32) void {
    // Flattened N, CA, C positions -> length 3*T (matches GVPInputFeaturizer._dihedrals on nan_to_num(coords))
    @memset(out, 0.0);
    if (T < 2) return;
    const n_pts = 3 * T;
    for (0..T) |res| {
        inline for (0..3) |ang_idx| {
            const p = res * 3 + ang_idx;
            // D[p] corresponds to dihedral across points (p-1, p, p+1, p+2) padded by [1, 2]
            if (p >= 1 and p + 2 < n_pts) {
                const x0 = coords[(p - 1) / 3][(p - 1) % 3];
                const x1 = coords[p / 3][p % 3];
                const x2 = coords[(p + 1) / 3][(p + 1) % 3];
                const x3 = coords[(p + 2) / 3][(p + 2) % 3];
                const u_2 = normalizeVec3(compute.vec3Sub(x1, x0));
                const u_1 = normalizeVec3(compute.vec3Sub(x2, x1));
                const u_0 = normalizeVec3(compute.vec3Sub(x3, x2));
                const n2 = normalizeVec3(compute.vec3Cross(u_2, u_1));
                const n1 = normalizeVec3(compute.vec3Cross(u_1, u_0));
                const cos_d = std.math.clamp(compute.vec3Dot(n2, n1), -1.0 + 1e-7, 1.0 - 1e-7);
                const dp = compute.vec3Dot(u_2, n1);
                const sgn: f32 = if (dp > 0.0) 1.0 else if (dp < 0.0) -1.0 else 0.0;
                const d = sgn * std.math.acos(cos_d);
                out[res * 6 + ang_idx] = @cos(d);
                out[res * 6 + 3 + ang_idx] = @sin(d);
            } else {
                out[res * 6 + ang_idx] = 1.0;
                out[res * 6 + 3 + ang_idx] = 0.0;
            }
        }
    }
}

fn getRotationFrame(ncac: [3][3]f32) [3][3]f32 {
    const v1 = compute.vec3Sub(ncac[2], ncac[1]); // C - CA
    const v2 = compute.vec3Sub(ncac[0], ncac[1]); // N - CA
    const e1 = normalizeVec3(v1);
    const d12 = compute.vec3Dot(e1, v2);
    const u_2: [3]f32 = .{ v2[0] - e1[0] * d12, v2[1] - e1[1] * d12, v2[2] - e1[2] * d12 };
    const e2 = normalizeVec3(u_2);
    const e3 = compute.vec3Cross(e1, e2);
    return .{ e1, e2, e3 };
}

/// Rotate vector `v` by `R^T` (matches `rotate(v, R.transpose(-2, -1))` in `gvp_transformer_encoder.py`).
/// Since rows of `R` are `[e1, e2, e3]`, `v @ R^T` = `[dot(v, e1), dot(v, e2), dot(v, e3)]`!
inline fn rotateToLocal(v: [3]f32, R: [3][3]f32) [3]f32 {
    return .{
        compute.vec3Dot(v, R[0]),
        compute.vec3Dot(v, R[1]),
        compute.vec3Dot(v, R[2]),
    };
}

// ============================================================================
// CPU Transformer Attention & Layers
// ============================================================================

fn mhaCpu(
    allocator: Allocator,
    Q: []const f32,
    K: []const f32,
    V: []const f32,
    pad_mask_k: []const u32,
    O: []f32,
    T_q: usize,
    T_k: usize,
    causal: bool,
) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const scores = try allocator.alloc(f32, T_k);
    defer allocator.free(scores);
    for (0..T_q) |i| {
        for (0..N_HEADS) |h| {
            const q = Q[i * D_MODEL + h * HEAD_DIM ..][0..HEAD_DIM];
            var max_s: f32 = -std.math.inf(f32);
            for (0..T_k) |j| {
                if ((causal and j > i) or pad_mask_k[j] != 0) {
                    scores[j] = -std.math.inf(f32);
                    continue;
                }
                const k = K[j * D_MODEL + h * HEAD_DIM ..][0..HEAD_DIM];
                const s = compute.dotSimd(q, k) * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            var denom: f32 = 0.0;
            const o = O[i * D_MODEL + h * HEAD_DIM ..][0..HEAD_DIM];
            @memset(o, 0.0);
            for (0..T_k) |j| {
                if ((causal and j > i) or pad_mask_k[j] != 0) continue;
                const w = @exp(scores[j] - max_s);
                denom += w;
                const v = V[j * D_MODEL + h * HEAD_DIM ..][0..HEAD_DIM];
                for (0..HEAD_DIM) |d| o[d] += w * v[d];
            }
            const inv: f32 = if (denom > 0.0) 1.0 / denom else 0.0;
            for (o) |*x| x.* *= inv;
        }
    }
}

fn encodeGvpAndEmbeddings(
    allocator: Allocator,
    m: *const Model,
    st: *const structure.Structure,
    gpu_dev: ?*const metal.Device,
) !struct { x: []f32, pad_mask: []u32, T: usize, L: usize } {
    const L = st.residues.len;
    const T = L + 2; // <pad>/BOS at 0, <pad>/EOS at L+1 (matches CoordBatchConverter)

    const coords = try allocator.alloc([3][3]f32, T);
    defer allocator.free(coords);
    const coord_mask = try allocator.alloc(bool, T);
    defer allocator.free(coord_mask);
    const pad_mask = try allocator.alloc(u32, T);
    errdefer allocator.free(pad_mask);
    const confidence = try allocator.alloc(f32, T);
    defer allocator.free(confidence);

    // Match CoordBatchConverter quirk: padded ends are filled with +inf (not NaN),
    // so padding_mask = isnan(...) is FALSE everywhere, coord_mask is FALSE at 0 and T-1,
    // and confidence = confidence * coord_mask + (-1) * padding_mask = 0.0 at 0 and T-1.
    coords[0] = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    coord_mask[0] = false;
    pad_mask[0] = 0;
    confidence[0] = 0.0;

    coords[T - 1] = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    coord_mask[T - 1] = false;
    pad_mask[T - 1] = 0;
    confidence[T - 1] = 0.0;

    for (st.residues, 0..) |r, i| {
        const ok = r.hasNCaC();
        coords[i + 1] = if (ok) .{ r.n, r.ca, r.c } else .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
        coord_mask[i + 1] = ok;
        pad_mask[i + 1] = 0;
        confidence[i + 1] = if (ok) 1.0 else 0.0;
    }

    // 1. Node input features: dihedrals (6) + coord_mask (1) = 7 scalars, 3 vectors
    const dihedrals = try allocator.alloc(f32, T * 6);
    defer allocator.free(dihedrals);
    getDihedrals(coords, coord_mask, T, dihedrals);

    const node_s_in = try allocator.alloc(f32, T * 7);
    defer allocator.free(node_s_in);
    const node_v_in = try allocator.alloc(f32, T * 3 * 3);
    defer allocator.free(node_v_in);
    @memset(node_v_in, 0.0);

    for (0..T) |i| {
        @memcpy(node_s_in[i * 7 ..][0..6], dihedrals[i * 6 ..][0..6]);
        node_s_in[i * 7 + 6] = if (coord_mask[i]) 1.0 else 0.0;

        // forward orientation: CA[i+1] - CA[i] (computed on nan_to_num(coords), including padded ends)
        const fwd = if (i + 1 < T)
            normalizeVec3(compute.vec3Sub(coords[i + 1][1], coords[i][1]))
        else
            [3]f32{ 0, 0, 0 };
        // backward orientation: CA[i-1] - CA[i]
        const bwd = if (i >= 1)
            normalizeVec3(compute.vec3Sub(coords[i - 1][1], coords[i][1]))
        else
            [3]f32{ 0, 0, 0 };
        // sidechain vector
        const sc = blk: {
            const c_v = normalizeVec3(compute.vec3Sub(coords[i][2], coords[i][1]));
            const n_v = normalizeVec3(compute.vec3Sub(coords[i][0], coords[i][1]));
            const bis = normalizeVec3(compute.vec3Add(c_v, n_v));
            const perp = normalizeVec3(compute.vec3Cross(c_v, n_v));
            const a = @sqrt(@as(f32, 1.0 / 3.0));
            const b = @sqrt(@as(f32, 2.0 / 3.0));
            break :blk [3]f32{ -bis[0] * a - perp[0] * b, -bis[1] * a - perp[1] * b, -bis[2] * a - perp[2] * b };
        };

        node_v_in[i * 9 + 0] = fwd[0];
        node_v_in[i * 9 + 1] = fwd[1];
        node_v_in[i * 9 + 2] = fwd[2];
        node_v_in[i * 9 + 3] = bwd[0];
        node_v_in[i * 9 + 4] = bwd[1];
        node_v_in[i * 9 + 5] = bwd[2];
        node_v_in[i * 9 + 6] = sc[0];
        node_v_in[i * 9 + 7] = sc[1];
        node_v_in[i * 9 + 8] = sc[2];
    }

    // 2. Build k-NN graph (k = min(30, T))
    const K = @min(TOP_K, T);
    const Pair = struct { d: f32, idx: u32 };
    const pairs = try allocator.alloc(Pair, T);
    defer allocator.free(pairs);

    const edge_src = try allocator.alloc(i32, T * K);
    defer allocator.free(edge_src);
    const edge_dst = try allocator.alloc(i32, T * K);
    defer allocator.free(edge_dst);
    const edge_dist = try allocator.alloc(f32, T * K);
    defer allocator.free(edge_dist);
    const edge_coord_ok = try allocator.alloc(bool, T * K);
    defer allocator.free(edge_coord_ok);
    const edge_res_ok = try allocator.alloc(bool, T * K);
    defer allocator.free(edge_res_ok);

    var evec_sum: [3]f32 = .{ 0, 0, 0 };
    var evec_cnt: usize = 0;

    for (0..T) |i| {
        for (0..T) |j| {
            const cm2 = coord_mask[i] and coord_mask[j];
            const rm2 = (pad_mask[i] == 0) and (pad_mask[j] == 0);
            const d_raw = if (cm2) normEps(compute.vec3Sub(coords[i][1], coords[j][1]), 1e-8) else 0.0;
            const dseq: f32 = @floatFromInt(if (i >= j) i - j else j - i);
            const d_adj = d_raw + (if (!cm2) 1e8 + dseq * 1e6 else 0.0) + (if (!rm2) @as(f32, 1e10) else 0.0);
            pairs[j] = .{ .d = d_adj, .idx = @intCast(j) };
        }
        std.sort.pdq(Pair, pairs, {}, struct {
            fn lt(_: void, a: Pair, b: Pair) bool {
                if (a.d != b.d) return a.d < b.d;
                return a.idx < b.idx;
            }
        }.lt);
        for (0..K) |k| {
            const e = i * K + k;
            const d = pairs[k].d;
            const j = pairs[k].idx;
            const cok = d < 5e7;
            const rok = d < 5e9;
            edge_src[e] = @intCast(i);
            edge_dst[e] = @intCast(j);
            edge_dist[e] = d;
            edge_coord_ok[e] = cok;
            edge_res_ok[e] = rok;
            if (cok) {
                const ev = compute.vec3Sub(coords[i][1], coords[j][1]);
                evec_sum = compute.vec3Add(evec_sum, ev);
                evec_cnt += 1;
            }
        }
    }
    const evec_mean: [3]f32 = if (evec_cnt > 0) .{
        evec_sum[0] / @as(f32, @floatFromInt(evec_cnt)),
        evec_sum[1] / @as(f32, @floatFromInt(evec_cnt)),
        evec_sum[2] / @as(f32, @floatFromInt(evec_cnt)),
    } else .{ 0, 0, 0 };

    // Edge features (34 scalars, 1 vector)
    const E_total = T * K;
    const edge_s_in = try allocator.alloc(f32, E_total * 34);
    defer allocator.free(edge_s_in);
    const edge_v_in = try allocator.alloc(f32, E_total * 3);
    defer allocator.free(edge_v_in);

    var freqs: [8]f32 = undefined;
    for (0..8) |fi| {
        freqs[fi] = @exp(@as(f32, @floatFromInt(2 * fi)) * -(@log(@as(f32, 10000.0)) / 16.0));
    }

    for (0..E_total) |e| {
        const s_i: usize = @intCast(edge_src[e]);
        const d_j: usize = @intCast(edge_dst[e]);
        const dst = edge_s_in[e * 34 ..][0..34];
        rbfLinspace(edge_dist[e], 0.0, 20.0, dst[0..16]);
        const diff: f32 = @floatFromInt(edge_src[e] - edge_dst[e]);
        for (0..8) |fi| {
            dst[16 + fi] = @cos(diff * freqs[fi]);
            dst[24 + fi] = @sin(diff * freqs[fi]);
        }
        dst[32] = if (!coord_mask[s_i]) 1.0 else 0.0;
        dst[33] = if (!coord_mask[d_j]) 1.0 else 0.0;

        const ev = if (edge_coord_ok[e]) compute.vec3Sub(coords[s_i][1], coords[d_j][1]) else evec_mean;
        const evn = normalizeVec3(ev);
        edge_v_in[e * 3 + 0] = evn[0];
        edge_v_in[e * 3 + 1] = evn[1];
        edge_v_in[e * 3 + 2] = evn[2];
    }

    // 3. Embed nodes & edges with GVP
    const node_s = try allocator.alloc(f32, T * GVP_S);
    defer allocator.free(node_s);
    const node_v = try allocator.alloc(f32, T * GVP_V * 3);
    defer allocator.free(node_v);
    try gvpForward(allocator, m.gvp_wv, node_s_in, node_v_in, node_s, node_v, T);
    gvpLayerNorm(node_s, node_v, m.gvp_wv_norm, T, GVP_S, GVP_V);

    const edge_s = try allocator.alloc(f32, E_total * GVP_ES);
    defer allocator.free(edge_s);
    const edge_v = try allocator.alloc(f32, E_total * GVP_EV * 3);
    defer allocator.free(edge_v);
    try gvpForward(allocator, m.gvp_we, edge_s_in, edge_v_in, edge_s, edge_v, E_total);
    gvpLayerNorm(edge_s, edge_v, m.gvp_we_norm, E_total, GVP_ES, GVP_EV);

    // Add confidence RBF embedding to GVP nodes
    const conf_rbf = try allocator.alloc(f32, T * 16);
    defer allocator.free(conf_rbf);
    for (0..T) |i| {
        rbfLinspace(confidence[i], 0.0, 1.0, conf_rbf[i * 16 ..][0..16]);
    }
    compute.linear(conf_rbf, m.gvp_embed_score.w, m.gvp_embed_score.b, node_s, T, GVP_S, 16, true);

    // Collect active edges (where coord_ok && res_ok)
    var active_cnt: usize = 0;
    for (0..E_total) |e| {
        if (edge_coord_ok[e] and edge_res_ok[e]) active_cnt += 1;
    }
    const a_src = try allocator.alloc(usize, active_cnt);
    defer allocator.free(a_src);
    const a_dst = try allocator.alloc(usize, active_cnt);
    defer allocator.free(a_dst);
    const a_es = try allocator.alloc(f32, active_cnt * GVP_ES);
    defer allocator.free(a_es);
    const a_ev = try allocator.alloc(f32, active_cnt * GVP_EV * 3);
    defer allocator.free(a_ev);
    const dst_deg = try allocator.alloc(f32, T);
    defer allocator.free(dst_deg);
    @memset(dst_deg, 0.0);

    var ai: usize = 0;
    for (0..E_total) |e| {
        if (!(edge_coord_ok[e] and edge_res_ok[e])) continue;
        const s: usize = @intCast(edge_src[e]);
        const d: usize = @intCast(edge_dst[e]);
        a_src[ai] = s;
        a_dst[ai] = d;
        @memcpy(a_es[ai * GVP_ES ..][0..GVP_ES], edge_s[e * GVP_ES ..][0..GVP_ES]);
        @memcpy(a_ev[ai * GVP_EV * 3 ..][0 .. GVP_EV * 3], edge_v[e * GVP_EV * 3 ..][0 .. GVP_EV * 3]);
        dst_deg[d] += 1.0;
        ai += 1;
    }

    // 4. Run 4 GVPConvLayers
    const msg_s_in = try allocator.alloc(f32, active_cnt * (2 * GVP_S + GVP_ES));
    defer allocator.free(msg_s_in);
    const msg_v_in = try allocator.alloc(f32, active_cnt * (2 * GVP_V + GVP_EV) * 3);
    defer allocator.free(msg_v_in);
    const m_s0 = try allocator.alloc(f32, active_cnt * GVP_S);
    defer allocator.free(m_s0);
    const m_v0 = try allocator.alloc(f32, active_cnt * GVP_V * 3);
    defer allocator.free(m_v0);
    const m_s1 = try allocator.alloc(f32, active_cnt * GVP_S);
    defer allocator.free(m_s1);
    const m_v1 = try allocator.alloc(f32, active_cnt * GVP_V * 3);
    defer allocator.free(m_v1);
    const agg_s = try allocator.alloc(f32, T * GVP_S);
    defer allocator.free(agg_s);
    const agg_v = try allocator.alloc(f32, T * GVP_V * 3);
    defer allocator.free(agg_v);
    const ff_hs = try allocator.alloc(f32, T * 4 * GVP_S);
    defer allocator.free(ff_hs);
    const ff_hv = try allocator.alloc(f32, T * 2 * GVP_V * 3);
    defer allocator.free(ff_hv);

    // Scratch Metal buffers for GVPConvLayers (unified memory zero-copy!)
    const use_gvp_gpu = (gpu_dev != null and m.gpu != null);
    var b_msg_s_in: ?metal.Buffer = null;
    var b_msg_v_in: ?metal.Buffer = null;
    var b_m_s0: ?metal.Buffer = null;
    var b_m_v0: ?metal.Buffer = null;
    var b_m_s1: ?metal.Buffer = null;
    var b_m_v1: ?metal.Buffer = null;
    var b_vt: ?metal.Buffer = null;
    var b_vh: ?metal.Buffer = null;
    var b_scat: ?metal.Buffer = null;
    var b_vraw: ?metal.Buffer = null;
    var b_gate: ?metal.Buffer = null;
    var b_ff_ns: ?metal.Buffer = null;
    var b_ff_nv: ?metal.Buffer = null;
    var b_ff_hs: ?metal.Buffer = null;
    var b_ff_hv: ?metal.Buffer = null;
    var b_ff_os: ?metal.Buffer = null;
    var b_ff_ov: ?metal.Buffer = null;
    if (use_gvp_gpu) {
        const d = gpu_dev.?;
        const max_n = @max(active_cnt, T);
        var max_vi: usize = 1;
        var max_hd: usize = 1;
        var max_scat: usize = 1;
        var max_vo: usize = 1;
        for (m.gvp_layers) |gl| {
            for (gl.msg) |g| {
                max_vi = @max(max_vi, g.vi);
                max_hd = @max(max_hd, g.h_dim);
                max_scat = @max(max_scat, g.si + g.h_dim);
                max_vo = @max(max_vo, g.vo);
            }
            for (gl.ff) |g| {
                max_vi = @max(max_vi, g.vi);
                max_hd = @max(max_hd, g.h_dim);
                max_scat = @max(max_scat, g.si + g.h_dim);
                max_vo = @max(max_vo, g.vo);
            }
        }
        b_msg_s_in = try d.allocBuffer(active_cnt * (2 * GVP_S + GVP_ES) * 4);
        b_msg_v_in = try d.allocBuffer(active_cnt * (2 * GVP_V + GVP_EV) * 3 * 4);
        b_m_s0 = try d.allocBuffer(active_cnt * GVP_S * 4);
        b_m_v0 = try d.allocBuffer(active_cnt * GVP_V * 3 * 4);
        b_m_s1 = try d.allocBuffer(active_cnt * GVP_S * 4);
        b_m_v1 = try d.allocBuffer(active_cnt * GVP_V * 3 * 4);
        b_vt = try d.allocBuffer(max_n * 3 * max_vi * 4);
        b_vh = try d.allocBuffer(max_n * 3 * max_hd * 4);
        b_scat = try d.allocBuffer(max_n * max_scat * 4);
        b_vraw = try d.allocBuffer(max_n * 3 * max_vo * 4);
        b_gate = try d.allocBuffer(max_n * max_vo * 4);
        b_ff_ns = try d.allocBuffer(T * GVP_S * 4);
        b_ff_nv = try d.allocBuffer(T * GVP_V * 3 * 4);
        b_ff_hs = try d.allocBuffer(T * 4 * GVP_S * 4);
        b_ff_hv = try d.allocBuffer(T * 2 * GVP_V * 3 * 4);
        b_ff_os = try d.allocBuffer(T * GVP_S * 4);
        b_ff_ov = try d.allocBuffer(T * GVP_V * 3 * 4);
    }
    defer {
        if (b_msg_s_in) |*b| b.deinit();
        if (b_msg_v_in) |*b| b.deinit();
        if (b_m_s0) |*b| b.deinit();
        if (b_m_v0) |*b| b.deinit();
        if (b_m_s1) |*b| b.deinit();
        if (b_m_v1) |*b| b.deinit();
        if (b_vt) |*b| b.deinit();
        if (b_vh) |*b| b.deinit();
        if (b_scat) |*b| b.deinit();
        if (b_vraw) |*b| b.deinit();
        if (b_gate) |*b| b.deinit();
        if (b_ff_ns) |*b| b.deinit();
        if (b_ff_nv) |*b| b.deinit();
        if (b_ff_hs) |*b| b.deinit();
        if (b_ff_hv) |*b| b.deinit();
        if (b_ff_os) |*b| b.deinit();
        if (b_ff_ov) |*b| b.deinit();
    }

    for (m.gvp_layers, 0..) |gl, li| {
        const s_buf = if (use_gvp_gpu) b_msg_s_in.?.slice(f32)[0 .. active_cnt * (2 * GVP_S + GVP_ES)] else msg_s_in;
        const v_buf = if (use_gvp_gpu) b_msg_v_in.?.slice(f32)[0 .. active_cnt * (2 * GVP_V + GVP_EV) * 3] else msg_v_in;
        // PyG MessagePassing flow="source_to_target": message = cat(x_j=src, edge_attr, x_i=dst)
        for (0..active_cnt) |e| {
            const s = a_src[e];
            const d = a_dst[e];
            const ds = s_buf[e * (2 * GVP_S + GVP_ES) ..][0 .. 2 * GVP_S + GVP_ES];
            @memcpy(ds[0..GVP_S], node_s[s * GVP_S ..][0..GVP_S]);
            @memcpy(ds[GVP_S .. GVP_S + GVP_ES], a_es[e * GVP_ES ..][0..GVP_ES]);
            @memcpy(ds[GVP_S + GVP_ES ..], node_s[d * GVP_S ..][0..GVP_S]);

            const dv = v_buf[e * (2 * GVP_V + GVP_EV) * 3 ..][0 .. (2 * GVP_V + GVP_EV) * 3];
            @memcpy(dv[0 .. GVP_V * 3], node_v[s * GVP_V * 3 ..][0 .. GVP_V * 3]);
            @memcpy(dv[GVP_V * 3 .. (GVP_V + GVP_EV) * 3], a_ev[e * GVP_EV * 3 ..][0 .. GVP_EV * 3]);
            @memcpy(dv[(GVP_V + GVP_EV) * 3 ..], node_v[d * GVP_V * 3 ..][0 .. GVP_V * 3]);
        }

        const msg_s_res = if (use_gvp_gpu) blk: {
            b_msg_s_in.?.syncToDevice();
            b_msg_v_in.?.syncToDevice();
            const dev = gpu_dev.?;
            const glg = &m.gpu.?.gvp_layers[li];
            const enc = try dev.beginCompute();
            encGvp(enc, dev, glg.msg[0], b_msg_s_in.?, b_msg_v_in.?, b_m_s0.?, b_m_v0.?, b_vt.?, b_vh.?, b_scat.?, b_vraw.?, b_gate.?, active_cnt);
            encGvp(enc, dev, glg.msg[1], b_m_s0.?, b_m_v0.?, b_m_s1.?, b_m_v1.?, b_vt.?, b_vh.?, b_scat.?, b_vraw.?, b_gate.?, active_cnt);
            encGvp(enc, dev, glg.msg[2], b_m_s1.?, b_m_v1.?, b_m_s0.?, b_m_v0.?, b_vt.?, b_vh.?, b_scat.?, b_vraw.?, b_gate.?, active_cnt);
            try enc.finish();
            b_m_s0.?.syncFromDevice();
            b_m_v0.?.syncFromDevice();
            break :blk b_m_s0.?.slice(f32)[0 .. active_cnt * GVP_S];
        } else blk: {
            try gvpForward(allocator, gl.msg[0], msg_s_in, msg_v_in, m_s0, m_v0, active_cnt);
            try gvpForward(allocator, gl.msg[1], m_s0, m_v0, m_s1, m_v1, active_cnt);
            try gvpForward(allocator, gl.msg[2], m_s1, m_v1, m_s0, m_v0, active_cnt);
            break :blk m_s0;
        };
        const msg_v_res = if (use_gvp_gpu) b_m_v0.?.slice(f32)[0 .. active_cnt * GVP_V * 3] else m_v0;

        // Mean aggregate at dst
        @memset(agg_s, 0.0);
        @memset(agg_v, 0.0);
        for (0..active_cnt) |e| {
            const d = a_dst[e];
            const ms = msg_s_res[e * GVP_S ..][0..GVP_S];
            const as = agg_s[d * GVP_S ..][0..GVP_S];
            for (0..GVP_S) |c| as[c] += ms[c];
            const mv = msg_v_res[e * GVP_V * 3 ..][0 .. GVP_V * 3];
            const av = agg_v[d * GVP_V * 3 ..][0 .. GVP_V * 3];
            for (0..GVP_V * 3) |c| av[c] += mv[c];
        }
        for (0..T) |d| {
            const inv_deg: f32 = if (dst_deg[d] > 0.0) 1.0 / dst_deg[d] else 0.0;
            const ns = node_s[d * GVP_S ..][0..GVP_S];
            const as = agg_s[d * GVP_S ..][0..GVP_S];
            for (0..GVP_S) |c| ns[c] += as[c] * inv_deg;
            const nv = node_v[d * GVP_V * 3 ..][0 .. GVP_V * 3];
            const av = agg_v[d * GVP_V * 3 ..][0 .. GVP_V * 3];
            for (0..GVP_V * 3) |c| nv[c] += av[c] * inv_deg;
        }
        gvpLayerNorm(node_s, node_v, gl.norm0, T, GVP_S, GVP_V);

        // Feedforward GVP
        if (use_gvp_gpu) {
            const dev = gpu_dev.?;
            const glg = &m.gpu.?.gvp_layers[li];
            b_ff_ns.?.writeSlice(f32, node_s);
            b_ff_nv.?.writeSlice(f32, node_v);
            const enc = try dev.beginCompute();
            encGvp(enc, dev, glg.ff[0], b_ff_ns.?, b_ff_nv.?, b_ff_hs.?, b_ff_hv.?, b_vt.?, b_vh.?, b_scat.?, b_vraw.?, b_gate.?, T);
            encGvp(enc, dev, glg.ff[1], b_ff_hs.?, b_ff_hv.?, b_ff_os.?, b_ff_ov.?, b_vt.?, b_vh.?, b_scat.?, b_vraw.?, b_gate.?, T);
            try enc.finish();
            b_ff_os.?.syncFromDevice();
            b_ff_ov.?.syncFromDevice();
            const os = b_ff_os.?.slice(f32)[0 .. T * GVP_S];
            const ov = b_ff_ov.?.slice(f32)[0 .. T * GVP_V * 3];
            for (0..T * GVP_S) |c| node_s[c] += os[c];
            for (0..T * GVP_V * 3) |c| node_v[c] += ov[c];
        } else {
            try gvpForward(allocator, gl.ff[0], node_s, node_v, ff_hs, ff_hv, T);
            try gvpForward(allocator, gl.ff[1], ff_hs, ff_hv, agg_s, agg_v, T);
            for (0..T * GVP_S) |c| node_s[c] += agg_s[c];
            for (0..T * GVP_V * 3) |c| node_v[c] += agg_v[c];
        }
        gvpLayerNorm(node_s, node_v, gl.norm1, T, GVP_S, GVP_V);
    }

    // 5. Combine all 5 encoder input embedding components + sinusoidal pos
    const x = try allocator.alloc(f32, T * D_MODEL);
    errdefer allocator.free(x);
    const tmp = try allocator.alloc(f32, T * D_MODEL);
    defer allocator.free(tmp);

    // (a) tokens (PAD at ends, MASK in interior) * sqrt(512)
    const enc_pos = try allocator.alloc(u32, T);
    defer allocator.free(enc_pos);
    for (0..T) |t| {
        const tok: u32 = if (pad_mask[t] != 0) PAD_IDX else MASK_IDX;
        enc_pos[t] = if (tok == PAD_IDX) PAD_IDX else @intCast(t + PAD_IDX + 1);
        const emb = m.enc_embed_tokens[tok * D_MODEL ..][0..D_MODEL];
        const dst = x[t * D_MODEL ..][0..D_MODEL];
        for (0..D_MODEL) |c| dst[c] = emb[c] * EMBED_SCALE;
    }

    // (b) dihedral features with unbiased Normalize
    compute.linear(dihedrals, m.enc_embed_dihedral.w, m.enc_embed_dihedral.b, tmp, T, D_MODEL, 6, false);
    compute.esmNormalize(tmp, m.enc_dihedral_gain, m.enc_dihedral_bias, tmp, T, D_MODEL, NORM_EPS);
    for (0..T * D_MODEL) |c| x[c] += tmp[c];

    // (c) gvp_out rotated into local frame (1792 -> 512)
    const gvp_local = try allocator.alloc(f32, T * 1792);
    defer allocator.free(gvp_local);
    // (d) raw input features rotated into local frame (15 -> 512)
    const feat_local = try allocator.alloc(f32, T * 15);
    defer allocator.free(feat_local);

    for (0..T) |t| {
        const R = getRotationFrame(coords[t]);
        const dst_g = gvp_local[t * 1792 ..][0..1792];
        @memcpy(dst_g[0..GVP_S], node_s[t * GVP_S ..][0..GVP_S]);
        for (0..GVP_V) |vc| {
            const v_orig: [3]f32 = .{
                node_v[(t * GVP_V + vc) * 3 + 0],
                node_v[(t * GVP_V + vc) * 3 + 1],
                node_v[(t * GVP_V + vc) * 3 + 2],
            };
            const vr = rotateToLocal(v_orig, R);
            dst_g[GVP_S + vc * 3 + 0] = vr[0];
            dst_g[GVP_S + vc * 3 + 1] = vr[1];
            dst_g[GVP_S + vc * 3 + 2] = vr[2];
        }

        const dst_f = feat_local[t * 15 ..][0..15];
        @memcpy(dst_f[0..6], dihedrals[t * 6 ..][0..6]);
        for (0..3) |vc| {
            const v_orig: [3]f32 = .{
                node_v_in[t * 9 + vc * 3 + 0],
                node_v_in[t * 9 + vc * 3 + 1],
                node_v_in[t * 9 + vc * 3 + 2],
            };
            const vr = rotateToLocal(v_orig, R);
            dst_f[6 + vc * 3 + 0] = vr[0];
            dst_f[6 + vc * 3 + 1] = vr[1];
            dst_f[6 + vc * 3 + 2] = vr[2];
        }
    }
    compute.linear(gvp_local, m.enc_embed_gvp_local.w, m.enc_embed_gvp_local.b, x, T, D_MODEL, 1792, true);
    compute.linear(feat_local, m.enc_embed_feat_local.w, m.enc_embed_feat_local.b, x, T, D_MODEL, 15, true);
    compute.linear(conf_rbf, m.enc_embed_scores.w, m.enc_embed_scores.b, x, T, D_MODEL, 16, true);

    addSinusoidalPos(x, enc_pos, D_MODEL);

    // Zero padded rows
    for (0..T) |t| {
        if (pad_mask[t] != 0) @memset(x[t * D_MODEL ..][0..D_MODEL], 0.0);
    }

    return .{ .x = x, .pad_mask = pad_mask, .T = T, .L = L };
}

fn runTransformerCpu(
    allocator: Allocator,
    m: *const Model,
    enc_x: []f32,
    pad_mask: []const u32,
    prev_tokens: []const u32,
    T: usize,
    T_dec: usize,
    logits_out: []f32,
) !void {
    const norm_x = try allocator.alloc(f32, @max(T, T_dec) * D_MODEL);
    defer allocator.free(norm_x);
    const Q = try allocator.alloc(f32, @max(T, T_dec) * D_MODEL);
    defer allocator.free(Q);
    const K = try allocator.alloc(f32, @max(T, T_dec) * D_MODEL);
    defer allocator.free(K);
    const V = try allocator.alloc(f32, @max(T, T_dec) * D_MODEL);
    defer allocator.free(V);
    const O = try allocator.alloc(f32, @max(T, T_dec) * D_MODEL);
    defer allocator.free(O);
    const ff_mid = try allocator.alloc(f32, @max(T, T_dec) * FFN_DIM);
    defer allocator.free(ff_mid);

    // Encoder layers (Pre-LN)
    for (m.enc_layers) |l| {
        compute.layerNorm(enc_x, l.self_attn_ln.w, l.self_attn_ln.b, norm_x, T, D_MODEL, LN_EPS);
        compute.linear(norm_x, l.self_attn.q.w, l.self_attn.q.b, Q, T, D_MODEL, D_MODEL, false);
        compute.linear(norm_x, l.self_attn.k.w, l.self_attn.k.b, K, T, D_MODEL, D_MODEL, false);
        compute.linear(norm_x, l.self_attn.v.w, l.self_attn.v.b, V, T, D_MODEL, D_MODEL, false);
        try mhaCpu(allocator, Q, K, V, pad_mask, O, T, T, false);
        compute.linear(O, l.self_attn.out.w, l.self_attn.out.b, enc_x, T, D_MODEL, D_MODEL, true);

        compute.layerNorm(enc_x, l.final_ln.w, l.final_ln.b, norm_x, T, D_MODEL, LN_EPS);
        compute.linearRelu(norm_x, l.fc1.w, l.fc1.b, ff_mid, T, FFN_DIM, D_MODEL);
        compute.linear(ff_mid, l.fc2.w, l.fc2.b, enc_x, T, D_MODEL, FFN_DIM, true);
    }
    compute.layerNorm(enc_x, m.enc_ln.w, m.enc_ln.b, enc_x, T, D_MODEL, LN_EPS);

    // Decoder embeddings
    const dec_x = try allocator.alloc(f32, T_dec * D_MODEL);
    defer allocator.free(dec_x);
    const dec_pos = try allocator.alloc(u32, T_dec);
    defer allocator.free(dec_pos);
    const dec_pad = try allocator.alloc(u32, T_dec);
    defer allocator.free(dec_pad);
    for (0..T_dec) |t| {
        const tok = prev_tokens[t];
        dec_pad[t] = if (tok == PAD_IDX) 1 else 0;
        dec_pos[t] = if (tok == PAD_IDX) PAD_IDX else @intCast(t + PAD_IDX + 1);
        const emb = m.dec_embed_tokens[tok * D_MODEL ..][0..D_MODEL];
        const dst = dec_x[t * D_MODEL ..][0..D_MODEL];
        for (0..D_MODEL) |c| dst[c] = emb[c] * EMBED_SCALE;
    }
    addSinusoidalPos(dec_x, dec_pos, D_MODEL);

    // Decoder layers (Pre-LN causal self-attn + cross-attn + FFN)
    for (m.dec_layers) |l| {
        compute.layerNorm(dec_x, l.self_attn_ln.w, l.self_attn_ln.b, norm_x, T_dec, D_MODEL, LN_EPS);
        compute.linear(norm_x, l.self_attn.q.w, l.self_attn.q.b, Q, T_dec, D_MODEL, D_MODEL, false);
        compute.linear(norm_x, l.self_attn.k.w, l.self_attn.k.b, K, T_dec, D_MODEL, D_MODEL, false);
        compute.linear(norm_x, l.self_attn.v.w, l.self_attn.v.b, V, T_dec, D_MODEL, D_MODEL, false);
        try mhaCpu(allocator, Q, K, V, dec_pad, O, T_dec, T_dec, true);
        compute.linear(O, l.self_attn.out.w, l.self_attn.out.b, dec_x, T_dec, D_MODEL, D_MODEL, true);

        compute.layerNorm(dec_x, l.enc_attn_ln.w, l.enc_attn_ln.b, norm_x, T_dec, D_MODEL, LN_EPS);
        compute.linear(norm_x, l.enc_attn.q.w, l.enc_attn.q.b, Q, T_dec, D_MODEL, D_MODEL, false);
        compute.linear(enc_x, l.enc_attn.k.w, l.enc_attn.k.b, K, T, D_MODEL, D_MODEL, false);
        compute.linear(enc_x, l.enc_attn.v.w, l.enc_attn.v.b, V, T, D_MODEL, D_MODEL, false);
        try mhaCpu(allocator, Q, K, V, pad_mask, O, T_dec, T, false);
        compute.linear(O, l.enc_attn.out.w, l.enc_attn.out.b, dec_x, T_dec, D_MODEL, D_MODEL, true);

        compute.layerNorm(dec_x, l.final_ln.w, l.final_ln.b, norm_x, T_dec, D_MODEL, LN_EPS);
        compute.linearRelu(norm_x, l.fc1.w, l.fc1.b, ff_mid, T_dec, FFN_DIM, D_MODEL);
        compute.linear(ff_mid, l.fc2.w, l.fc2.b, dec_x, T_dec, D_MODEL, FFN_DIM, true);
    }
    compute.layerNorm(dec_x, m.dec_ln.w, m.dec_ln.b, dec_x, T_dec, D_MODEL, LN_EPS);
    compute.linear(dec_x, m.dec_out_proj, null, logits_out, T_dec, VOCAB, D_MODEL, false);
}

const LinearParams = extern struct { M: u32, N: u32, K: u32 };
const LNParams = extern struct { rows: u32, cols: u32, eps: f32 };
const MHAParams = extern struct { T_q: u32, T_k: u32, num_heads: u32, head_dim: u32, scale: f32, causal: u32 };

const GemmParams = extern struct { M: u32, N: u32, K: u32, flags: u32 };
const GVPNormPackParams = extern struct { N: u32, si: u32, hd: u32, eps: f32 };
const GVPVOutParams = extern struct { N: u32, vo: u32, has_act: u32 };

fn encGemm(enc: metal.Encoder, dev: *const metal.Device, X: metal.Buffer, W: metal.Buffer, B: ?metal.Buffer, Y: metal.Buffer, M: usize, N: usize, K: usize, accum: bool, act: u32) void {
    var flags: u32 = act << 2;
    if (B != null) flags |= 1;
    if (accum) flags |= 2;
    const p: GemmParams = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), .flags = flags };
    enc.setPipeline(dev.p_gemm_sg);
    enc.setBuffer(0, X, 0);
    enc.setBuffer(1, W, 0);
    enc.setBuffer(2, if (B) |b| b else W, 0);
    enc.setBuffer(3, Y, 0);
    enc.setBytes(4, &p, @sizeOf(GemmParams));
    enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = (M + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

fn encGvp(
    enc: metal.Encoder,
    dev: *const metal.Device,
    g: GvpGpu,
    s_in: metal.Buffer,
    v_in: metal.Buffer,
    s_out: metal.Buffer,
    v_out: metal.Buffer,
    b_vt: metal.Buffer,
    b_vh: metal.Buffer,
    b_scat: metal.Buffer,
    b_vraw: metal.Buffer,
    b_gate: metal.Buffer,
    N: usize,
) void {
    const sh = [2]u32{ @intCast(N), @intCast(g.vi) };
    enc.setPipeline(dev.p_gvp_transpose_v);
    enc.setBuffer(0, v_in, 0);
    enc.setBuffer(1, b_vt, 0);
    enc.setBytes(2, &sh, 8);
    enc.dispatch(.{ .width = g.vi, .height = N, .depth = 1 }, .{ .width = @min(g.vi, 32), .height = @min(N, 8), .depth = 1 });
    enc.barrier();

    encGemm(enc, dev, b_vt, g.wh, null, b_vh, N * 3, g.h_dim, g.vi, false, 0);
    enc.barrier();

    const pp: GVPNormPackParams = .{ .N = @intCast(N), .si = @intCast(g.si), .hd = @intCast(g.h_dim), .eps = 1e-8 };
    enc.setPipeline(dev.p_gvp_pack_s_cat);
    enc.setBuffer(0, s_in, 0);
    enc.setBuffer(1, b_vh, 0);
    enc.setBuffer(2, b_scat, 0);
    enc.setBytes(3, &pp, @sizeOf(GVPNormPackParams));
    enc.dispatch(.{ .width = g.si + g.h_dim, .height = N, .depth = 1 }, .{ .width = 32, .height = @min(N, 8), .depth = 1 });
    enc.barrier();

    encGemm(enc, dev, b_scat, g.ws_w, g.ws_b, s_out, N, g.so, g.si + g.h_dim, false, if (g.has_scalar_act) 1 else 0);
    if (g.vo > 0) {
        encGemm(enc, dev, b_vh, g.wv.?, null, b_vraw, N * 3, g.vo, g.h_dim, false, 0);
        enc.barrier();
        if (g.has_vector_act and g.wg_w != null) {
            encGemm(enc, dev, s_out, g.wg_w.?, g.wg_b, b_gate, N, g.vo, g.so, false, 0);
            enc.barrier();
        }
        const vp: GVPVOutParams = .{ .N = @intCast(N), .vo = @intCast(g.vo), .has_act = if (g.has_vector_act) 1 else 0 };
        enc.setPipeline(dev.p_gvp_gate_vout);
        enc.setBuffer(0, b_vraw, 0);
        enc.setBuffer(1, b_gate, 0);
        enc.setBuffer(2, v_out, 0);
        enc.setBytes(3, &vp, @sizeOf(GVPVOutParams));
        enc.dispatch(.{ .width = g.vo, .height = N, .depth = 1 }, .{ .width = @min(g.vo, 32), .height = @min(N, 8), .depth = 1 });
    }
    enc.barrier();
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

fn runTransformerGpu(
    m: *Model,
    dev: *const metal.Device,
    enc_x: []const f32,
    pad_mask: []const u32,
    prev_tokens: []const u32,
    T: usize,
    T_dec: usize,
    logits_out: []f32,
) !void {
    try m.uploadToGpu(dev);
    const gw = &m.gpu.?;
    const T_max = @max(T, T_dec);

    const dec_x_host = try m.allocator.alloc(f32, T_dec * D_MODEL);
    defer m.allocator.free(dec_x_host);
    const dec_pos = try m.allocator.alloc(u32, T_dec);
    defer m.allocator.free(dec_pos);
    const dec_pad_host = try m.allocator.alloc(u32, T_dec);
    defer m.allocator.free(dec_pad_host);
    for (0..T_dec) |t| {
        const tok = prev_tokens[t];
        dec_pad_host[t] = if (tok == PAD_IDX) 1 else 0;
        dec_pos[t] = if (tok == PAD_IDX) PAD_IDX else @intCast(t + PAD_IDX + 1);
        const emb = m.dec_embed_tokens[tok * D_MODEL ..][0..D_MODEL];
        const dst = dec_x_host[t * D_MODEL ..][0..D_MODEL];
        for (0..D_MODEL) |c| dst[c] = emb[c] * EMBED_SCALE;
    }
    addSinusoidalPos(dec_x_host, dec_pos, D_MODEL);

    const b_enc = try dev.uploadF32(enc_x);
    defer b_enc.deinit();
    const b_dec = try dev.uploadF32(dec_x_host);
    defer b_dec.deinit();
    const b_pad = try dev.uploadU32(pad_mask);
    defer b_pad.deinit();
    const b_dec_pad = try dev.uploadU32(dec_pad_host);
    defer b_dec_pad.deinit();

    const b_norm = try dev.allocBuffer(T_max * D_MODEL * 4);
    defer b_norm.deinit();
    const b_Q = try dev.allocBuffer(T_max * D_MODEL * 4);
    defer b_Q.deinit();
    const b_K = try dev.allocBuffer(T_max * D_MODEL * 4);
    defer b_K.deinit();
    const b_V = try dev.allocBuffer(T_max * D_MODEL * 4);
    defer b_V.deinit();
    const b_O = try dev.allocBuffer(T_max * D_MODEL * 4);
    defer b_O.deinit();
    const b_ff = try dev.allocBuffer(T_max * FFN_DIM * 4);
    defer b_ff.deinit();
    const b_logits = try dev.allocBuffer(T_dec * VOCAB * 4);
    defer b_logits.deinit();

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const enc = try dev.beginCompute();

    // 8 Transformer encoder layers in a single command buffer (simdgroup_float8x8 GEMM)
    for (gw.enc_layers) |l| {
        encLN(enc, dev, b_enc, l.sa_ln_w, l.sa_ln_b, b_norm, T, D_MODEL);
        enc.barrier();
        encGemm(enc, dev, b_norm, l.sa.qw, l.sa.qb, b_Q, T, D_MODEL, D_MODEL, false, 0);
        encGemm(enc, dev, b_norm, l.sa.kw, l.sa.kb, b_K, T, D_MODEL, D_MODEL, false, 0);
        encGemm(enc, dev, b_norm, l.sa.vw, l.sa.vb, b_V, T, D_MODEL, D_MODEL, false, 0);
        enc.barrier();
        const mp_enc: MHAParams = .{ .T_q = @intCast(T), .T_k = @intCast(T), .num_heads = N_HEADS, .head_dim = HEAD_DIM, .scale = scale, .causal = 0 };
        enc.setPipeline(dev.p_mha_self);
        enc.setBuffer(0, b_Q, 0);
        enc.setBuffer(1, b_K, 0);
        enc.setBuffer(2, b_V, 0);
        enc.setBuffer(3, b_pad, 0);
        enc.setBuffer(4, b_O, 0);
        enc.setBytes(5, &mp_enc, @sizeOf(MHAParams));
        enc.dispatch(.{ .width = N_HEADS, .height = T, .depth = 1 }, .{ .width = N_HEADS, .height = @min(T, 32), .depth = 1 });
        enc.barrier();
        encGemm(enc, dev, b_O, l.sa.ow, l.sa.ob, b_enc, T, D_MODEL, D_MODEL, true, 0);
        enc.barrier();

        encLN(enc, dev, b_enc, l.fin_ln_w, l.fin_ln_b, b_norm, T, D_MODEL);
        enc.barrier();
        encGemm(enc, dev, b_norm, l.fc1_w, l.fc1_b, b_ff, T, FFN_DIM, D_MODEL, false, 1);
        enc.barrier();
        encGemm(enc, dev, b_ff, l.fc2_w, l.fc2_b, b_enc, T, D_MODEL, FFN_DIM, true, 0);
        enc.barrier();
    }
    encLN(enc, dev, b_enc, gw.enc_final_ln_w, gw.enc_final_ln_b, b_enc, T, D_MODEL);
    enc.barrier();

    // 8 Transformer decoder layers in the SAME single command buffer!
    for (gw.dec_layers) |l| {
        encLN(enc, dev, b_dec, l.sa_ln_w, l.sa_ln_b, b_norm, T_dec, D_MODEL);
        enc.barrier();
        encGemm(enc, dev, b_norm, l.sa.qw, l.sa.qb, b_Q, T_dec, D_MODEL, D_MODEL, false, 0);
        encGemm(enc, dev, b_norm, l.sa.kw, l.sa.kb, b_K, T_dec, D_MODEL, D_MODEL, false, 0);
        encGemm(enc, dev, b_norm, l.sa.vw, l.sa.vb, b_V, T_dec, D_MODEL, D_MODEL, false, 0);
        enc.barrier();
        const mp_self: MHAParams = .{ .T_q = @intCast(T_dec), .T_k = @intCast(T_dec), .num_heads = N_HEADS, .head_dim = HEAD_DIM, .scale = scale, .causal = 1 };
        enc.setPipeline(dev.p_mha_self);
        enc.setBuffer(0, b_Q, 0);
        enc.setBuffer(1, b_K, 0);
        enc.setBuffer(2, b_V, 0);
        enc.setBuffer(3, b_dec_pad, 0);
        enc.setBuffer(4, b_O, 0);
        enc.setBytes(5, &mp_self, @sizeOf(MHAParams));
        enc.dispatch(.{ .width = N_HEADS, .height = T_dec, .depth = 1 }, .{ .width = N_HEADS, .height = @min(T_dec, 32), .depth = 1 });
        enc.barrier();
        encGemm(enc, dev, b_O, l.sa.ow, l.sa.ob, b_dec, T_dec, D_MODEL, D_MODEL, true, 0);
        enc.barrier();

        encLN(enc, dev, b_dec, l.ea_ln_w, l.ea_ln_b, b_norm, T_dec, D_MODEL);
        enc.barrier();
        encGemm(enc, dev, b_norm, l.ea.qw, l.ea.qb, b_Q, T_dec, D_MODEL, D_MODEL, false, 0);
        encGemm(enc, dev, b_enc, l.ea.kw, l.ea.kb, b_K, T, D_MODEL, D_MODEL, false, 0);
        encGemm(enc, dev, b_enc, l.ea.vw, l.ea.vb, b_V, T, D_MODEL, D_MODEL, false, 0);
        enc.barrier();
        const mp_cross: MHAParams = .{ .T_q = @intCast(T_dec), .T_k = @intCast(T), .num_heads = N_HEADS, .head_dim = HEAD_DIM, .scale = scale, .causal = 0 };
        enc.setPipeline(dev.p_mha_cross);
        enc.setBuffer(0, b_Q, 0);
        enc.setBuffer(1, b_K, 0);
        enc.setBuffer(2, b_V, 0);
        enc.setBuffer(3, b_pad, 0);
        enc.setBuffer(4, b_O, 0);
        enc.setBytes(5, &mp_cross, @sizeOf(MHAParams));
        enc.dispatch(.{ .width = N_HEADS, .height = T_dec, .depth = 1 }, .{ .width = N_HEADS, .height = @min(T_dec, 32), .depth = 1 });
        enc.barrier();
        encGemm(enc, dev, b_O, l.ea.ow, l.ea.ob, b_dec, T_dec, D_MODEL, D_MODEL, true, 0);
        enc.barrier();

        encLN(enc, dev, b_dec, l.fin_ln_w, l.fin_ln_b, b_norm, T_dec, D_MODEL);
        enc.barrier();
        encGemm(enc, dev, b_norm, l.fc1_w, l.fc1_b, b_ff, T_dec, FFN_DIM, D_MODEL, false, 1);
        enc.barrier();
        encGemm(enc, dev, b_ff, l.fc2_w, l.fc2_b, b_dec, T_dec, D_MODEL, FFN_DIM, true, 0);
        enc.barrier();
    }
    encLN(enc, dev, b_dec, gw.dec_final_ln_w, gw.dec_final_ln_b, b_dec, T_dec, D_MODEL);
    enc.barrier();

    encGemm(enc, dev, b_dec, gw.out_proj_w, null, b_logits, T_dec, VOCAB, D_MODEL, false, 0);
    try enc.finish();

    b_logits.readSlice(f32, logits_out);
}

pub const ScoreResult = struct {
    allocator: Allocator,
    L: usize,
    log_probs: []f32, // [L, 35]
    logits: []f32, // [L, 35]
    mean_nll: f32,
    valid_count: usize,

    pub fn deinit(self: *ScoreResult) void {
        self.allocator.free(self.log_probs);
        self.allocator.free(self.logits);
        self.* = undefined;
    }
};

pub const DesignResult = struct {
    allocator: Allocator,
    seq: []u8,
    score: f32,
    seq_recovery: f32,

    pub fn deinit(self: *DesignResult) void {
        self.allocator.free(self.seq);
        self.* = undefined;
    }
};

/// Teacher-forced scoring returning per-residue log-probabilities `[L, 35]` matching
/// `esm.inverse_folding.util.get_sequence_loss()` (positions 0..L-1 correspond to `prev_output_tokens = [<cath>, s_0, ..., s_{L-2}]`).
pub fn score(
    allocator: Allocator,
    m: *Model,
    st: *const structure.Structure,
    gpu_dev: ?*const metal.Device,
) !ScoreResult {
    const emb = try encodeGvpAndEmbeddings(allocator, m, st, gpu_dev);
    defer allocator.free(emb.x);
    defer allocator.free(emb.pad_mask);

    const L = emb.L;
    const T_dec = L + 1;
    const prev_tokens = try allocator.alloc(u32, T_dec);
    defer allocator.free(prev_tokens);
    prev_tokens[0] = CATH_IDX;
    for (0..L) |i| prev_tokens[i + 1] = aa1ToEsmIdx(st.residues[i].aa_char);

    const logits_full = try allocator.alloc(f32, T_dec * VOCAB);
    defer allocator.free(logits_full);

    if (gpu_dev) |dev| {
        try runTransformerGpu(m, dev, emb.x, emb.pad_mask, prev_tokens, emb.T, T_dec, logits_full);
    } else {
        try runTransformerCpu(allocator, m, emb.x, emb.pad_mask, prev_tokens, emb.T, T_dec, logits_full);
    }

    // First L positions predict residues 0..L-1 (matching `prev_output_tokens = tokens[:, :-1]`, `target = tokens[:, 1:]`).
    const logits = try allocator.alloc(f32, L * VOCAB);
    errdefer allocator.free(logits);
    @memcpy(logits, logits_full[0 .. L * VOCAB]);

    const log_probs = try allocator.alloc(f32, L * VOCAB);
    errdefer allocator.free(log_probs);
    compute.logSoftmaxRows(logits, log_probs, L, VOCAB);

    var nll_sum: f64 = 0.0;
    var valid: usize = 0;
    for (0..L) |i| {
        if (st.residues[i].hasNCaC()) {
            const target_tok = aa1ToEsmIdx(st.residues[i].aa_char);
            nll_sum += -@as(f64, log_probs[i * VOCAB + target_tok]);
            valid += 1;
        }
    }
    return .{
        .allocator = allocator,
        .L = L,
        .log_probs = log_probs,
        .logits = logits,
        .mean_nll = if (valid > 0) @floatCast(nll_sum / @as(f64, @floatFromInt(valid))) else 0.0,
        .valid_count = valid,
    };
}

/// Autoregressive N->C sequence design with KV-free direct decoding (fixed positions preserved).
pub fn design(
    allocator: Allocator,
    m: *Model,
    st: *const structure.Structure,
    fixed: []const bool,
    num_seqs: usize,
    temperature: f32,
    seed: u64,
    gpu_dev: ?*const metal.Device,
) ![]DesignResult {
    const emb = try encodeGvpAndEmbeddings(allocator, m, st, gpu_dev);
    defer allocator.free(emb.x);
    defer allocator.free(emb.pad_mask);

    const L = emb.L;
    const T = emb.T;
    const enc_base = try allocator.alloc(f32, T * D_MODEL);
    defer allocator.free(enc_base);
    @memcpy(enc_base, emb.x);

    // Run encoder layers ONCE on CPU
    {
        const norm_x = try allocator.alloc(f32, T * D_MODEL);
        defer allocator.free(norm_x);
        const Q = try allocator.alloc(f32, T * D_MODEL);
        defer allocator.free(Q);
        const K = try allocator.alloc(f32, T * D_MODEL);
        defer allocator.free(K);
        const V = try allocator.alloc(f32, T * D_MODEL);
        defer allocator.free(V);
        const O = try allocator.alloc(f32, T * D_MODEL);
        defer allocator.free(O);
        const ff_mid = try allocator.alloc(f32, T * FFN_DIM);
        defer allocator.free(ff_mid);
        for (m.enc_layers) |l| {
            compute.layerNorm(enc_base, l.self_attn_ln.w, l.self_attn_ln.b, norm_x, T, D_MODEL, LN_EPS);
            compute.linear(norm_x, l.self_attn.q.w, l.self_attn.q.b, Q, T, D_MODEL, D_MODEL, false);
            compute.linear(norm_x, l.self_attn.k.w, l.self_attn.k.b, K, T, D_MODEL, D_MODEL, false);
            compute.linear(norm_x, l.self_attn.v.w, l.self_attn.v.b, V, T, D_MODEL, D_MODEL, false);
            try mhaCpu(allocator, Q, K, V, emb.pad_mask, O, T, T, false);
            compute.linear(O, l.self_attn.out.w, l.self_attn.out.b, enc_base, T, D_MODEL, D_MODEL, true);
            compute.layerNorm(enc_base, l.final_ln.w, l.final_ln.b, norm_x, T, D_MODEL, LN_EPS);
            compute.linearRelu(norm_x, l.fc1.w, l.fc1.b, ff_mid, T, FFN_DIM, D_MODEL);
            compute.linear(ff_mid, l.fc2.w, l.fc2.b, enc_base, T, D_MODEL, FFN_DIM, true);
        }
        compute.layerNorm(enc_base, m.enc_ln.w, m.enc_ln.b, enc_base, T, D_MODEL, LN_EPS);
    }

    const results = try allocator.alloc(DesignResult, num_seqs);
    errdefer allocator.free(results);

    var rng = compute.Rng.init(seed);
    const tokens = try allocator.alloc(u32, L + 1);
    defer allocator.free(tokens);
    // KV cache per decoder layer: self_k/self_v [n_dec][L, D], cross_k/cross_v [n_dec][T, D]
    const self_k = try allocator.alloc([]f32, m.n_dec);
    const self_v = try allocator.alloc([]f32, m.n_dec);
    const cross_k = try allocator.alloc([]f32, m.n_dec);
    const cross_v = try allocator.alloc([]f32, m.n_dec);
    defer {
        for (0..m.n_dec) |i| {
            allocator.free(self_k[i]);
            allocator.free(self_v[i]);
            allocator.free(cross_k[i]);
            allocator.free(cross_v[i]);
        }
        allocator.free(self_k);
        allocator.free(self_v);
        allocator.free(cross_k);
        allocator.free(cross_v);
    }
    for (0..m.n_dec) |i| {
        self_k[i] = try allocator.alloc(f32, (L + 1) * D_MODEL);
        self_v[i] = try allocator.alloc(f32, (L + 1) * D_MODEL);
        cross_k[i] = try allocator.alloc(f32, T * D_MODEL);
        cross_v[i] = try allocator.alloc(f32, T * D_MODEL);
        compute.linear(enc_base, m.dec_layers[i].enc_attn.k.w, m.dec_layers[i].enc_attn.k.b, cross_k[i], T, D_MODEL, D_MODEL, false);
        compute.linear(enc_base, m.dec_layers[i].enc_attn.v.w, m.dec_layers[i].enc_attn.v.b, cross_v[i], T, D_MODEL, D_MODEL, false);
    }

    var x_t: [D_MODEL]f32 = undefined;
    var norm_t: [D_MODEL]f32 = undefined;
    var q_t: [D_MODEL]f32 = undefined;
    var o_t: [D_MODEL]f32 = undefined;
    var ff_t: [FFN_DIM]f32 = undefined;
    var logits_t: [VOCAB]f32 = undefined;
    var lp_t: [VOCAB]f32 = undefined;
    var scaled_aa: [20]f32 = undefined;
    var probs_aa: [20]f32 = undefined;
    const dummy_pad = try allocator.alloc(u32, L + 1);
    defer allocator.free(dummy_pad);
    @memset(dummy_pad, 0);

    for (0..num_seqs) |si| {
        tokens[0] = CATH_IDX;
        var nll_sum: f64 = 0.0;
        var match_count: usize = 0;
        var designed_count: usize = 0;
        const seq = try allocator.alloc(u8, L);

        for (0..L) |pos| {
            const tok = tokens[pos];
            const emb_r = m.dec_embed_tokens[tok * D_MODEL ..][0..D_MODEL];
            for (0..D_MODEL) |c| x_t[c] = emb_r[c] * EMBED_SCALE;
            const p_val = [_]u32{@intCast(pos + PAD_IDX + 1)};
            addSinusoidalPos(&x_t, &p_val, D_MODEL);

            for (0..m.n_dec) |li| {
                const l = m.dec_layers[li];
                compute.layerNorm(&x_t, l.self_attn_ln.w, l.self_attn_ln.b, &norm_t, 1, D_MODEL, LN_EPS);
                compute.linear(&norm_t, l.self_attn.q.w, l.self_attn.q.b, &q_t, 1, D_MODEL, D_MODEL, false);
                compute.linear(&norm_t, l.self_attn.k.w, l.self_attn.k.b, self_k[li][pos * D_MODEL ..][0..D_MODEL], 1, D_MODEL, D_MODEL, false);
                compute.linear(&norm_t, l.self_attn.v.w, l.self_attn.v.b, self_v[li][pos * D_MODEL ..][0..D_MODEL], 1, D_MODEL, D_MODEL, false);
                try mhaCpu(allocator, &q_t, self_k[li][0 .. (pos + 1) * D_MODEL], self_v[li][0 .. (pos + 1) * D_MODEL], dummy_pad[0 .. pos + 1], &o_t, 1, pos + 1, false);
                compute.linear(&o_t, l.self_attn.out.w, l.self_attn.out.b, &x_t, 1, D_MODEL, D_MODEL, true);

                compute.layerNorm(&x_t, l.enc_attn_ln.w, l.enc_attn_ln.b, &norm_t, 1, D_MODEL, LN_EPS);
                compute.linear(&norm_t, l.enc_attn.q.w, l.enc_attn.q.b, &q_t, 1, D_MODEL, D_MODEL, false);
                try mhaCpu(allocator, &q_t, cross_k[li], cross_v[li], emb.pad_mask, &o_t, 1, T, false);
                compute.linear(&o_t, l.enc_attn.out.w, l.enc_attn.out.b, &x_t, 1, D_MODEL, D_MODEL, true);

                compute.layerNorm(&x_t, l.final_ln.w, l.final_ln.b, &norm_t, 1, D_MODEL, LN_EPS);
                compute.linearRelu(&norm_t, l.fc1.w, l.fc1.b, &ff_t, 1, FFN_DIM, D_MODEL);
                compute.linear(&ff_t, l.fc2.w, l.fc2.b, &x_t, 1, D_MODEL, FFN_DIM, true);
            }
            compute.layerNorm(&x_t, m.dec_ln.w, m.dec_ln.b, &x_t, 1, D_MODEL, LN_EPS);
            compute.linear(&x_t, m.dec_out_proj, null, &logits_t, 1, VOCAB, D_MODEL, false);
            compute.logSoftmaxRows(&logits_t, &lp_t, 1, VOCAB);

            const native_tok = aa1ToEsmIdx(st.residues[pos].aa_char);
            const chosen_tok: u32 = if (!fixed[pos]) blk: {
                const inv_t = 1.0 / @max(temperature, 1e-4);
                for (0..20) |a| scaled_aa[a] = logits_t[4 + a] * inv_t;
                compute.softmaxRow(&scaled_aa, &probs_aa);
                const pick = @as(u32, @intCast(4 + rng.sampleCategorical(&probs_aa)));
                nll_sum += -@as(f64, lp_t[pick]);
                if (pick == native_tok) match_count += 1;
                designed_count += 1;
                break :blk pick;
            } else native_tok;

            tokens[pos + 1] = chosen_tok;
            seq[pos] = esmIdxToAa1(chosen_tok);
        }
        results[si] = .{
            .allocator = allocator,
            .seq = seq,
            .score = if (designed_count > 0) @floatCast(nll_sum / @as(f64, @floatFromInt(designed_count))) else 0.0,
            .seq_recovery = if (designed_count > 0) @as(f32, @floatFromInt(match_count)) / @as(f32, @floatFromInt(designed_count)) else 0.0,
        };
    }

    return results;
}
