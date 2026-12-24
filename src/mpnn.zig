//! Pure-Zig + Apple Metal implementation of ProteinMPNN (vanilla/soluble) and LigandMPNN.
//!
//! Architecture & numerical details match `dauparas/ProteinMPNN` and `dauparas/LigandMPNN`:
//!   - ProteinFeatures: k-NN on CA (k=48 ProteinMPNN, k=32 LigandMPNN), 25-pair x 16-bin RBF
//!     (2..22 Å, eps=1e-6), ±32 relative sequence position + inter-chain bin (66-d one-hot).
//!   - ProteinFeaturesLigand: nearest M=25 hetero context atoms per residue by CB^2 distance,
//!     147-d periodic table one-hot (Z, group, period), 5 x 16-bin backbone-ligand RBF,
//!     4 local-frame angle features, ligand-ligand 16-bin RBF edges, 2x DecLayerJ + 2x DecLayer.
//!   - 3 EncLayer + 3 DecLayer blocks, exact erf-based GELU, LayerNorm(eps=1e-5), scale=30.0.
//!   - Modes: teacher-forced scoring, unconditional (backbone-only) scoring, autoregressive sampling.

const std = @import("std");
const Allocator = std.mem.Allocator;
const safetensors = @import("safetensors.zig");
const structure = @import("structure.zig");
const compute = @import("compute.zig");
const metal = @import("metal.zig");

const D_DEFAULT = 128;
const NUM_RBF = 16;
const NUM_POS = 16;
const MAX_REL_FEAT = 32;
const POS_VOCAB = 2 * MAX_REL_FEAT + 2; // 66
const VOCAB = 21;
const LN_EPS: f32 = 1e-5;
const MSG_SCALE_INV: f32 = 1.0 / 30.0;

// Periodic table group (0..18) and period (0..7) for atomic numbers Z=0..118 (exact match to LigandMPNN).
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

pub const LinearW = struct {
    w: []const f32,
    b: ?[]const f32,
    out_dim: usize,
    in_dim: usize,
};

pub const NormW = struct {
    w: []const f32,
    b: []const f32,
};

pub const EncLayerW = struct {
    norm1: NormW,
    norm2: NormW,
    norm3: NormW,
    w1: LinearW,
    w2: LinearW,
    w3: LinearW,
    w11: LinearW,
    w12: LinearW,
    w13: LinearW,
    ff_in: LinearW,
    ff_out: LinearW,
};

pub const DecLayerW = struct {
    norm1: NormW,
    norm2: NormW,
    w1: LinearW,
    w2: LinearW,
    w3: LinearW,
    ff_in: LinearW,
    ff_out: LinearW,
};

const EncLayerGpu = struct {
    norm1_w: metal.Buffer,
    norm1_b: metal.Buffer,
    norm2_w: metal.Buffer,
    norm2_b: metal.Buffer,
    norm3_w: metal.Buffer,
    norm3_b: metal.Buffer,
    w1_w: metal.Buffer,
    w1_b: metal.Buffer,
    w2_w: metal.Buffer,
    w2_b: metal.Buffer,
    w3_w: metal.Buffer,
    w3_b: metal.Buffer,
    w11_w: metal.Buffer,
    w11_b: metal.Buffer,
    w12_w: metal.Buffer,
    w12_b: metal.Buffer,
    w13_w: metal.Buffer,
    w13_b: metal.Buffer,
    ff_in_w: metal.Buffer,
    ff_in_b: metal.Buffer,
    ff_out_w: metal.Buffer,
    ff_out_b: metal.Buffer,

    fn upload(dev: *const metal.Device, l: EncLayerW) !EncLayerGpu {
        return .{
            .norm1_w = try dev.uploadF32(l.norm1.w),
            .norm1_b = try dev.uploadF32(l.norm1.b),
            .norm2_w = try dev.uploadF32(l.norm2.w),
            .norm2_b = try dev.uploadF32(l.norm2.b),
            .norm3_w = try dev.uploadF32(l.norm3.w),
            .norm3_b = try dev.uploadF32(l.norm3.b),
            .w1_w = try dev.uploadF32(l.w1.w),
            .w1_b = try dev.uploadF32(l.w1.b.?),
            .w2_w = try dev.uploadF32(l.w2.w),
            .w2_b = try dev.uploadF32(l.w2.b.?),
            .w3_w = try dev.uploadF32(l.w3.w),
            .w3_b = try dev.uploadF32(l.w3.b.?),
            .w11_w = try dev.uploadF32(l.w11.w),
            .w11_b = try dev.uploadF32(l.w11.b.?),
            .w12_w = try dev.uploadF32(l.w12.w),
            .w12_b = try dev.uploadF32(l.w12.b.?),
            .w13_w = try dev.uploadF32(l.w13.w),
            .w13_b = try dev.uploadF32(l.w13.b.?),
            .ff_in_w = try dev.uploadF32(l.ff_in.w),
            .ff_in_b = try dev.uploadF32(l.ff_in.b.?),
            .ff_out_w = try dev.uploadF32(l.ff_out.w),
            .ff_out_b = try dev.uploadF32(l.ff_out.b.?),
        };
    }

    fn deinit(self: *EncLayerGpu) void {
        self.norm1_w.deinit();
        self.norm1_b.deinit();
        self.norm2_w.deinit();
        self.norm2_b.deinit();
        self.norm3_w.deinit();
        self.norm3_b.deinit();
        self.w1_w.deinit();
        self.w1_b.deinit();
        self.w2_w.deinit();
        self.w2_b.deinit();
        self.w3_w.deinit();
        self.w3_b.deinit();
        self.w11_w.deinit();
        self.w11_b.deinit();
        self.w12_w.deinit();
        self.w12_b.deinit();
        self.w13_w.deinit();
        self.w13_b.deinit();
        self.ff_in_w.deinit();
        self.ff_in_b.deinit();
        self.ff_out_w.deinit();
        self.ff_out_b.deinit();
    }
};

const DecLayerGpu = struct {
    norm1_w: metal.Buffer,
    norm1_b: metal.Buffer,
    norm2_w: metal.Buffer,
    norm2_b: metal.Buffer,
    w1_w: metal.Buffer,
    w1_b: metal.Buffer,
    w2_w: metal.Buffer,
    w2_b: metal.Buffer,
    w3_w: metal.Buffer,
    w3_b: metal.Buffer,
    ff_in_w: metal.Buffer,
    ff_in_b: metal.Buffer,
    ff_out_w: metal.Buffer,
    ff_out_b: metal.Buffer,

    fn upload(dev: *const metal.Device, l: DecLayerW) !DecLayerGpu {
        return .{
            .norm1_w = try dev.uploadF32(l.norm1.w),
            .norm1_b = try dev.uploadF32(l.norm1.b),
            .norm2_w = try dev.uploadF32(l.norm2.w),
            .norm2_b = try dev.uploadF32(l.norm2.b),
            .w1_w = try dev.uploadF32(l.w1.w),
            .w1_b = try dev.uploadF32(l.w1.b.?),
            .w2_w = try dev.uploadF32(l.w2.w),
            .w2_b = try dev.uploadF32(l.w2.b.?),
            .w3_w = try dev.uploadF32(l.w3.w),
            .w3_b = try dev.uploadF32(l.w3.b.?),
            .ff_in_w = try dev.uploadF32(l.ff_in.w),
            .ff_in_b = try dev.uploadF32(l.ff_in.b.?),
            .ff_out_w = try dev.uploadF32(l.ff_out.w),
            .ff_out_b = try dev.uploadF32(l.ff_out.b.?),
        };
    }

    fn deinit(self: *DecLayerGpu) void {
        self.norm1_w.deinit();
        self.norm1_b.deinit();
        self.norm2_w.deinit();
        self.norm2_b.deinit();
        self.w1_w.deinit();
        self.w1_b.deinit();
        self.w2_w.deinit();
        self.w2_b.deinit();
        self.w3_w.deinit();
        self.w3_b.deinit();
        self.ff_in_w.deinit();
        self.ff_in_b.deinit();
        self.ff_out_w.deinit();
        self.ff_out_b.deinit();
    }
};

const GpuWeights = struct {
    dev: *const metal.Device,
    w_e_w: metal.Buffer,
    w_e_b: metal.Buffer,
    w_out_w: metal.Buffer,
    w_out_b: metal.Buffer,
    enc: []EncLayerGpu,
    dec: []DecLayerGpu,
    // LigandMPNN context encoder weights (optional)
    has_ligand: bool,
    w_v_w: ?metal.Buffer = null,
    w_v_b: ?metal.Buffer = null,
    w_c_w: ?metal.Buffer = null,
    w_c_b: ?metal.Buffer = null,
    w_nodes_y_w: ?metal.Buffer = null,
    w_nodes_y_b: ?metal.Buffer = null,
    w_edges_y_w: ?metal.Buffer = null,
    w_edges_y_b: ?metal.Buffer = null,
    v_c_w: ?metal.Buffer = null,
    v_c_norm_w: ?metal.Buffer = null,
    v_c_norm_b: ?metal.Buffer = null,
    ctx_enc: []DecLayerGpu = &.{},
    y_ctx_enc: []DecLayerGpu = &.{},
    allocator: Allocator,

    fn deinit(self: *GpuWeights) void {
        self.w_e_w.deinit();
        self.w_e_b.deinit();
        self.w_out_w.deinit();
        self.w_out_b.deinit();
        for (self.enc) |*l| l.deinit();
        self.allocator.free(self.enc);
        for (self.dec) |*l| l.deinit();
        self.allocator.free(self.dec);
        if (self.has_ligand) {
            self.w_v_w.?.deinit();
            self.w_v_b.?.deinit();
            self.w_c_w.?.deinit();
            self.w_c_b.?.deinit();
            self.w_nodes_y_w.?.deinit();
            self.w_nodes_y_b.?.deinit();
            self.w_edges_y_w.?.deinit();
            self.w_edges_y_b.?.deinit();
            self.v_c_w.?.deinit();
            self.v_c_norm_w.?.deinit();
            self.v_c_norm_b.?.deinit();
            for (self.ctx_enc) |*l| l.deinit();
            self.allocator.free(self.ctx_enc);
            for (self.y_ctx_enc) |*l| l.deinit();
            self.allocator.free(self.y_ctx_enc);
        }
    }
};

pub const Model = struct {
    allocator: Allocator,
    store: safetensors.Store,
    is_ligand: bool,
    top_k: usize,
    atom_context_num: usize,
    hidden_dim: usize,
    num_enc: usize,
    num_dec: usize,
    num_ctx: usize,

    // Shared feature weights
    pos_emb: LinearW,
    edge_emb: LinearW,
    norm_edges: NormW,

    // Core weights
    w_e: LinearW,
    w_s: []const f32, // [21, D]
    w_out: LinearW,
    enc_layers: []EncLayerW,
    dec_layers: []DecLayerW,

    // LigandMPNN-specific weights
    node_proj_down: ?LinearW = null,
    norm_nodes: ?NormW = null,
    type_linear: ?LinearW = null,
    y_nodes_emb: ?LinearW = null,
    y_edges_emb: ?LinearW = null,
    norm_y_nodes: ?NormW = null,
    norm_y_edges: ?NormW = null,
    w_v: ?LinearW = null,
    w_c: ?LinearW = null,
    w_nodes_y: ?LinearW = null,
    w_edges_y: ?LinearW = null,
    v_c: ?LinearW = null,
    v_c_norm: ?NormW = null,
    ctx_layers: []DecLayerW = &.{},
    y_ctx_layers: []DecLayerW = &.{},

    // Optional resident Metal weights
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

    fn loadEncLayer(store: *const safetensors.Store, allocator: Allocator, i: usize) !EncLayerW {
        const p = try std.fmt.allocPrint(allocator, "encoder_layers.{d}", .{i});
        defer allocator.free(p);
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

    fn loadDecLayer(store: *const safetensors.Store, allocator: Allocator, prefix: []const u8, i: usize) !DecLayerW {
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

        const is_ligand = store.get("context_encoder_layers.0.W1.weight") != null;
        const top_k = store.getMetaInt("num_edges", if (is_ligand) 32 else 48);
        const atom_context_num = store.getMetaInt("atom_context_num", 25);
        const hidden_dim = store.getMetaInt("hidden_dim", D_DEFAULT);
        const num_enc = store.getMetaInt("num_encoder_layers", 3);
        const num_dec = store.getMetaInt("num_decoder_layers", 3);
        const num_ctx = if (is_ligand) store.getMetaInt("num_context_layers", 2) else 0;

        const enc_layers = try allocator.alloc(EncLayerW, num_enc);
        errdefer allocator.free(enc_layers);
        for (0..num_enc) |i| enc_layers[i] = try loadEncLayer(&store, allocator, i);

        const dec_layers = try allocator.alloc(DecLayerW, num_dec);
        errdefer allocator.free(dec_layers);
        for (0..num_dec) |i| dec_layers[i] = try loadDecLayer(&store, allocator, "decoder_layers", i);

        var m: Model = .{
            .allocator = allocator,
            .store = store,
            .is_ligand = is_ligand,
            .top_k = top_k,
            .atom_context_num = atom_context_num,
            .hidden_dim = hidden_dim,
            .num_enc = num_enc,
            .num_dec = num_dec,
            .num_ctx = num_ctx,
            .pos_emb = try loadLinear(&store, allocator, "features.embeddings.linear", true),
            .edge_emb = try loadLinear(&store, allocator, "features.edge_embedding", false),
            .norm_edges = try loadNorm(&store, allocator, "features.norm_edges"),
            .w_e = try loadLinear(&store, allocator, "W_e", true),
            .w_s = try store.sliceF32("W_s.weight"),
            .w_out = try loadLinear(&store, allocator, "W_out", true),
            .enc_layers = enc_layers,
            .dec_layers = dec_layers,
        };

        if (is_ligand) {
            m.node_proj_down = try loadLinear(&m.store, allocator, "features.node_project_down", true);
            m.norm_nodes = try loadNorm(&m.store, allocator, "features.norm_nodes");
            m.type_linear = try loadLinear(&m.store, allocator, "features.type_linear", true);
            m.y_nodes_emb = try loadLinear(&m.store, allocator, "features.y_nodes", false);
            m.y_edges_emb = try loadLinear(&m.store, allocator, "features.y_edges", false);
            m.norm_y_nodes = try loadNorm(&m.store, allocator, "features.norm_y_nodes");
            m.norm_y_edges = try loadNorm(&m.store, allocator, "features.norm_y_edges");
            m.w_v = try loadLinear(&m.store, allocator, "W_v", true);
            m.w_c = try loadLinear(&m.store, allocator, "W_c", true);
            m.w_nodes_y = try loadLinear(&m.store, allocator, "W_nodes_y", true);
            m.w_edges_y = try loadLinear(&m.store, allocator, "W_edges_y", true);
            m.v_c = try loadLinear(&m.store, allocator, "V_C", false);
            m.v_c_norm = try loadNorm(&m.store, allocator, "V_C_norm");

            const ctx_layers = try allocator.alloc(DecLayerW, num_ctx);
            errdefer allocator.free(ctx_layers);
            for (0..num_ctx) |i| ctx_layers[i] = try loadDecLayer(&m.store, allocator, "context_encoder_layers", i);
            const y_ctx_layers = try allocator.alloc(DecLayerW, num_ctx);
            errdefer allocator.free(y_ctx_layers);
            for (0..num_ctx) |i| y_ctx_layers[i] = try loadDecLayer(&m.store, allocator, "y_context_encoder_layers", i);
            m.ctx_layers = ctx_layers;
            m.y_ctx_layers = y_ctx_layers;
        }
        return m;
    }

    pub fn uploadToGpu(self: *Model, dev: *const metal.Device) !void {
        if (self.gpu != null) return;
        const enc = try self.allocator.alloc(EncLayerGpu, self.num_enc);
        for (0..self.num_enc) |i| enc[i] = try EncLayerGpu.upload(dev, self.enc_layers[i]);
        const dec = try self.allocator.alloc(DecLayerGpu, self.num_dec);
        for (0..self.num_dec) |i| dec[i] = try DecLayerGpu.upload(dev, self.dec_layers[i]);

        var gw: GpuWeights = .{
            .dev = dev,
            .allocator = self.allocator,
            .w_e_w = try dev.uploadF32(self.w_e.w),
            .w_e_b = try dev.uploadF32(self.w_e.b.?),
            .w_out_w = try dev.uploadF32(self.w_out.w),
            .w_out_b = try dev.uploadF32(self.w_out.b.?),
            .enc = enc,
            .dec = dec,
            .has_ligand = self.is_ligand,
        };
        if (self.is_ligand) {
            gw.w_v_w = try dev.uploadF32(self.w_v.?.w);
            gw.w_v_b = try dev.uploadF32(self.w_v.?.b.?);
            gw.w_c_w = try dev.uploadF32(self.w_c.?.w);
            gw.w_c_b = try dev.uploadF32(self.w_c.?.b.?);
            gw.w_nodes_y_w = try dev.uploadF32(self.w_nodes_y.?.w);
            gw.w_nodes_y_b = try dev.uploadF32(self.w_nodes_y.?.b.?);
            gw.w_edges_y_w = try dev.uploadF32(self.w_edges_y.?.w);
            gw.w_edges_y_b = try dev.uploadF32(self.w_edges_y.?.b.?);
            gw.v_c_w = try dev.uploadF32(self.v_c.?.w);
            gw.v_c_norm_w = try dev.uploadF32(self.v_c_norm.?.w);
            gw.v_c_norm_b = try dev.uploadF32(self.v_c_norm.?.b);
            const ctx_enc = try self.allocator.alloc(DecLayerGpu, self.num_ctx);
            for (0..self.num_ctx) |i| ctx_enc[i] = try DecLayerGpu.upload(dev, self.ctx_layers[i]);
            const y_ctx_enc = try self.allocator.alloc(DecLayerGpu, self.num_ctx);
            for (0..self.num_ctx) |i| y_ctx_enc[i] = try DecLayerGpu.upload(dev, self.y_ctx_layers[i]);
            gw.ctx_enc = ctx_enc;
            gw.y_ctx_enc = y_ctx_enc;
        }
        self.gpu = gw;
    }

    pub fn deinit(self: *Model) void {
        if (self.gpu) |*gw| gw.deinit();
        self.allocator.free(self.enc_layers);
        self.allocator.free(self.dec_layers);
        if (self.is_ligand) {
            self.allocator.free(self.ctx_layers);
            self.allocator.free(self.y_ctx_layers);
        }
        self.store.deinit();
        self.* = undefined;
    }
};

pub const ScoreResult = struct {
    allocator: Allocator,
    L: usize,
    log_probs: []f32, // [L, 21]
    logits: []f32, // [L, 21]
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
    score: f32, // mean NLL over designed positions
    seq_recovery: f32, // fraction matching native over designed positions

    pub fn deinit(self: *DesignResult) void {
        self.allocator.free(self.seq);
        self.* = undefined;
    }
};

const GraphFeatures = struct {
    L: usize,
    K: usize,
    D: usize,
    M: usize, // atom_context_num (0 for ProteinMPNN)
    E: []f32, // [L, K, D]
    E_idx: []u32, // [L, K]
    mask: []f32, // [L]
    mask_attend_enc: []f32, // [L, K]
    S: []u8, // [L]
    // LigandMPNN context features
    V: []f32 = &.{}, // [L, M, D]
    Y_nodes: []f32 = &.{}, // [L, M, D]
    Y_edges: []f32 = &.{}, // [L, M, M, D]
    Y_m: []f32 = &.{}, // [L, M]
    allocator: Allocator,

    fn deinit(self: *GraphFeatures) void {
        self.allocator.free(self.E);
        self.allocator.free(self.E_idx);
        self.allocator.free(self.mask);
        self.allocator.free(self.mask_attend_enc);
        self.allocator.free(self.S);
        if (self.V.len > 0) self.allocator.free(self.V);
        if (self.Y_nodes.len > 0) self.allocator.free(self.Y_nodes);
        if (self.Y_edges.len > 0) self.allocator.free(self.Y_edges);
        if (self.Y_m.len > 0) self.allocator.free(self.Y_m);
    }
};

const DistIdx = struct {
    d: f32,
    idx: u32,
};

fn buildRIdxProteinMPNN(allocator: Allocator, st: *const structure.Structure) ![]i32 {
    const L = st.residues.len;
    const r = try allocator.alloc(i32, L);
    if (L == 0) return r;
    // Match ProteinMPNN `parse_PDB_biounits` + `tied_featurize`:
    // within a chain, preserve residue-number gaps (`resseq` diff); across chains, add +100 offset.
    var cur_pos: i32 = 0;
    r[0] = 0;
    for (1..L) |i| {
        const prev = st.residues[i - 1];
        const cur = st.residues[i];
        if (cur.chain_idx == prev.chain_idx) {
            const delta = cur.resseq - prev.resseq;
            cur_pos += if (delta > 0) delta else 1;
        } else {
            cur_pos += 1;
        }
        r[i] = 100 * cur.chain_idx + cur_pos;
    }
    return r;
}

fn buildRIdxLigandMPNN(allocator: Allocator, st: *const structure.Structure) ![]i32 {
    const L = st.residues.len;
    const r = try allocator.alloc(i32, L);
    var count: i32 = 0;
    var prev: i32 = -100000;
    for (st.residues, 0..) |res, i| {
        if (prev == res.resseq) count += 1;
        r[i] = res.resseq + count;
        prev = res.resseq;
    }
    return r;
}

fn extractFeatures(allocator: Allocator, m: *const Model, st: *const structure.Structure, use_atom_context: bool) !GraphFeatures {
    const L = st.residues.len;
    const K = @min(m.top_k, L);
    const D = m.hidden_dim;
    const M = if (m.is_ligand) m.atom_context_num else 0;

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
    const mask = try allocator.alloc(f32, L);
    errdefer allocator.free(mask);
    const S = try allocator.alloc(u8, L);
    errdefer allocator.free(S);

    for (st.residues, 0..) |r, i| {
        const ok = r.hasAllBackbone();
        mask[i] = if (ok) 1.0 else 0.0;
        N[i] = if (ok) r.n else .{ 0, 0, 0 };
        CA[i] = if (ok) r.ca else .{ 0, 0, 0 };
        C[i] = if (ok) r.c else .{ 0, 0, 0 };
        O[i] = if (ok) r.o else .{ 0, 0, 0 };
        CB[i] = if (ok) compute.virtualCb(r.n, r.ca, r.c) else .{ 0, 0, 0 };
        S[i] = r.aa_idx;
    }

    const r_idx = if (m.is_ligand)
        try buildRIdxLigandMPNN(allocator, st)
    else
        try buildRIdxProteinMPNN(allocator, st);
    defer allocator.free(r_idx);

    // Pairwise CA k-NN
    const E_idx = try allocator.alloc(u32, L * K);
    errdefer allocator.free(E_idx);
    const D_row = try allocator.alloc(f32, L);
    defer allocator.free(D_row);
    const pairs = try allocator.alloc(DistIdx, L);
    defer allocator.free(pairs);

    for (0..L) |i| {
        var d_max: f32 = 0.0;
        for (0..L) |j| {
            const m2 = mask[i] * mask[j];
            const d = m2 * compute.vec3DistEps(CA[i], CA[j], 1e-6);
            D_row[j] = d;
            if (d > d_max) d_max = d;
        }
        for (0..L) |j| {
            const m2 = mask[i] * mask[j];
            pairs[j] = .{
                .d = D_row[j] + (1.0 - m2) * d_max,
                .idx = @intCast(j),
            };
        }
        std.sort.pdq(DistIdx, pairs, {}, struct {
            fn lt(_: void, a: DistIdx, b: DistIdx) bool {
                if (a.d != b.d) return a.d < b.d;
                return a.idx < b.idx;
            }
        }.lt);
        for (0..K) |k| {
            E_idx[i * K + k] = pairs[k].idx;
        }
    }

    const mask_attend_enc = try allocator.alloc(f32, L * K);
    errdefer allocator.free(mask_attend_enc);
    for (0..L) |i| {
        for (0..K) |k| {
            const j = E_idx[i * K + k];
            mask_attend_enc[i * K + k] = mask[i] * mask[j];
        }
    }

    // Build edge_in = 16 + 25*16 = 416 features
    const edge_in = NUM_POS + 25 * NUM_RBF;
    const raw_e = try allocator.alloc(f32, L * K * edge_in);
    defer allocator.free(raw_e);

    for (0..L) |i| {
        for (0..K) |k| {
            const j: usize = E_idx[i * K + k];
            const dst = raw_e[(i * K + k) * edge_in ..][0..edge_in];

            // Positional encoding (linear over 66-d one-hot = column lookup + bias)
            const same_chain = (st.residues[i].chain_idx == st.residues[j].chain_idx);
            const bucket: usize = if (same_chain) blk: {
                const off = r_idx[i] - r_idx[j] + MAX_REL_FEAT;
                const clipped = std.math.clamp(off, 0, 2 * MAX_REL_FEAT);
                break :blk @intCast(clipped);
            } else 2 * MAX_REL_FEAT + 1;

            const pb = m.pos_emb.b.?;
            for (0..NUM_POS) |p_i| {
                dst[p_i] = m.pos_emb.w[p_i * POS_VOCAB + bucket] + pb[p_i];
            }

            // 25 exact RBF pairs matching ProteinMPNN / LigandMPNN
            const pair_coords = [25][2][3]f32{
                .{ CA[i], CA[j] }, .{ N[i], N[j] },  .{ C[i], C[j] },  .{ O[i], O[j] },   .{ CB[i], CB[j] },
                .{ CA[i], N[j] },  .{ CA[i], C[j] }, .{ CA[i], O[j] }, .{ CA[i], CB[j] }, .{ N[i], C[j] },
                .{ N[i], O[j] },   .{ N[i], CB[j] }, .{ CB[i], C[j] }, .{ CB[i], O[j] },  .{ O[i], C[j] },
                .{ N[i], CA[j] },  .{ C[i], CA[j] }, .{ O[i], CA[j] }, .{ CB[i], CA[j] }, .{ C[i], N[j] },
                .{ O[i], N[j] },   .{ CB[i], N[j] }, .{ C[i], CB[j] }, .{ O[i], CB[j] },  .{ C[i], O[j] },
            };
            inline for (0..25) |p_idx| {
                const d = compute.vec3DistEps(pair_coords[p_idx][0], pair_coords[p_idx][1], 1e-6);
                compute.rbf16(d, 2.0, 22.0, dst[NUM_POS + p_idx * NUM_RBF ..][0..NUM_RBF]);
            }
        }
    }

    const E = try allocator.alloc(f32, L * K * D);
    errdefer allocator.free(E);
    compute.linear(raw_e, m.edge_emb.w, null, E, L * K, D, edge_in, false);
    compute.layerNorm(E, m.norm_edges.w, m.norm_edges.b, E, L * K, D, LN_EPS);

    var gf: GraphFeatures = .{
        .allocator = allocator,
        .L = L,
        .K = K,
        .D = D,
        .M = M,
        .E = E,
        .E_idx = E_idx,
        .mask = mask,
        .mask_attend_enc = mask_attend_enc,
        .S = S,
    };

    if (m.is_ligand) {
        const ctx_all = st.context_atoms;
        const n_ctx = ctx_all.len;

        const Y = try allocator.alloc([3]f32, L * M);
        defer allocator.free(Y);
        const Y_t = try allocator.alloc(u8, L * M);
        defer allocator.free(Y_t);
        const Y_m = try allocator.alloc(f32, L * M);
        errdefer allocator.free(Y_m);
        @memset(Y, .{ 0, 0, 0 });
        @memset(Y_t, 0);
        @memset(Y_m, 0.0);

        if (n_ctx > 0) {
            const cpairs = try allocator.alloc(DistIdx, n_ctx);
            defer allocator.free(cpairs);
            const take = @min(M, n_ctx);
            for (0..L) |i| {
                for (0..n_ctx) |a| {
                    const m_cby = mask[i];
                    const dx = CB[i][0] - ctx_all[a].pos[0];
                    const dy = CB[i][1] - ctx_all[a].pos[1];
                    const dz = CB[i][2] - ctx_all[a].pos[2];
                    const l2 = dx * dx + dy * dy + dz * dz;
                    cpairs[a] = .{
                        .d = l2 * m_cby + (1.0 - m_cby) * 1000.0,
                        .idx = @intCast(a),
                    };
                }
                std.sort.pdq(DistIdx, cpairs, {}, struct {
                    fn lt(_: void, a: DistIdx, b: DistIdx) bool {
                        if (a.d != b.d) return a.d < b.d;
                        return a.idx < b.idx;
                    }
                }.lt);
                for (0..take) |slot| {
                    const a = cpairs[slot].idx;
                    Y[i * M + slot] = ctx_all[a].pos;
                    Y_t[i * M + slot] = ctx_all[a].element;
                    Y_m[i * M + slot] = if (use_atom_context) 1.0 else 0.0;
                }
            }
        }

        // Build V [L, M, 128] and Y_nodes [L, M, 128]
        const raw_v = try allocator.alloc(f32, L * M * 148);
        defer allocator.free(raw_v);
        const raw_yt = try allocator.alloc(f32, L * M * 147);
        defer allocator.free(raw_yt);
        @memset(raw_yt, 0.0);

        const tl_w = m.type_linear.?.w;
        const tl_b = m.type_linear.?.b.?;

        for (0..L) |i| {
            // Residue local frame for angle features: v1 = N - CA, v2 = C - CA
            const v1 = compute.vec3Sub(N[i], CA[i]);
            const v2 = compute.vec3Sub(C[i], CA[i]);
            const v1_norm = @max(@sqrt(compute.vec3Dot(v1, v1)), 1e-12);
            const e1: [3]f32 = .{ v1[0] / v1_norm, v1[1] / v1_norm, v1[2] / v1_norm };
            const dot12 = compute.vec3Dot(e1, v2);
            const u_2: [3]f32 = .{ v2[0] - e1[0] * dot12, v2[1] - e1[1] * dot12, v2[2] - e1[2] * dot12 };
            const u2_norm = @max(@sqrt(compute.vec3Dot(u_2, u_2)), 1e-12);
            const e2: [3]f32 = .{ u_2[0] / u2_norm, u_2[1] / u2_norm, u_2[2] / u2_norm };
            const e3 = compute.vec3Cross(e1, e2);

            for (0..M) |slot| {
                const im = i * M + slot;
                const y_pos = Y[im];
                const z: usize = if (Y_t[im] <= 118) Y_t[im] else 0;
                const g: usize = pt_group[z];
                const p: usize = pt_period[z];

                const yt_row = raw_yt[im * 147 ..][0..147];
                yt_row[z] = 1.0;
                yt_row[120 + g] = 1.0;
                yt_row[139 + p] = 1.0;

                const dst = raw_v[im * 148 ..][0..148];
                compute.rbf16(compute.vec3DistEps(N[i], y_pos, 1e-6), 2.0, 22.0, dst[0..16]);
                compute.rbf16(compute.vec3DistEps(CA[i], y_pos, 1e-6), 2.0, 22.0, dst[16..32]);
                compute.rbf16(compute.vec3DistEps(C[i], y_pos, 1e-6), 2.0, 22.0, dst[32..48]);
                compute.rbf16(compute.vec3DistEps(O[i], y_pos, 1e-6), 2.0, 22.0, dst[48..64]);
                compute.rbf16(compute.vec3DistEps(CB[i], y_pos, 1e-6), 2.0, 22.0, dst[64..80]);

                // type_linear(Y_t_1hot_) = sum of 3 columns + bias
                for (0..64) |o| {
                    const row_w = tl_w[o * 147 ..][0..147];
                    dst[80 + o] = row_w[z] + row_w[120 + g] + row_w[139 + p] + tl_b[o];
                }

                // Local-frame angle features
                const diff = compute.vec3Sub(y_pos, CA[i]);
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

        const V = try allocator.alloc(f32, L * M * D);
        errdefer allocator.free(V);
        compute.linear(raw_v, m.node_proj_down.?.w, m.node_proj_down.?.b, V, L * M, D, 148, false);
        compute.layerNorm(V, m.norm_nodes.?.w, m.norm_nodes.?.b, V, L * M, D, LN_EPS);

        const Y_nodes = try allocator.alloc(f32, L * M * D);
        errdefer allocator.free(Y_nodes);
        compute.linear(raw_yt, m.y_nodes_emb.?.w, null, Y_nodes, L * M, D, 147, false);
        compute.layerNorm(Y_nodes, m.norm_y_nodes.?.w, m.norm_y_nodes.?.b, Y_nodes, L * M, D, LN_EPS);

        // Build Y_edges [L, M, M, 128]
        const raw_ye = try allocator.alloc(f32, L * M * M * NUM_RBF);
        defer allocator.free(raw_ye);
        for (0..L) |i| {
            for (0..M) |a| {
                const ya = Y[i * M + a];
                for (0..M) |b| {
                    const yb = Y[i * M + b];
                    const d = compute.vec3DistEps(ya, yb, 1e-6);
                    compute.rbf16(d, 2.0, 22.0, raw_ye[((i * M + a) * M + b) * NUM_RBF ..][0..NUM_RBF]);
                }
            }
        }
        const Y_edges = try allocator.alloc(f32, L * M * M * D);
        errdefer allocator.free(Y_edges);
        compute.linear(raw_ye, m.y_edges_emb.?.w, null, Y_edges, L * M * M, D, NUM_RBF, false);
        compute.layerNorm(Y_edges, m.norm_y_edges.?.w, m.norm_y_edges.?.b, Y_edges, L * M * M, D, LN_EPS);

        gf.V = V;
        gf.Y_nodes = Y_nodes;
        gf.Y_edges = Y_edges;
        gf.Y_m = Y_m;
    }

    return gf;
}

// ============================================================================
// CPU Encoder / Context Encoder / Decoder
// ============================================================================

fn runEncLayerCpu(
    allocator: Allocator,
    l: EncLayerW,
    h_V: []f32,
    h_E: []f32,
    E_idx: []const u32,
    mask_v: []const f32,
    mask_attend: []const f32,
    L: usize,
    K: usize,
    D: usize,
) !void {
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

    // Build h_EV = [h_V[i], h_E[i,k], h_V[j]]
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

    // Masked sum pool / 30 + residual + norm1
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

    // FFN + residual + norm2 + mask_V
    compute.linearGelu(h_V, l.ff_in.w, l.ff_in.b, ff_mid, L, 4 * D, D);
    compute.linear(ff_mid, l.ff_out.w, l.ff_out.b, dh, L, D, 4 * D, false);
    for (0..L * D) |x| dh[x] += h_V[x];
    compute.layerNorm(dh, l.norm2.w, l.norm2.b, h_V, L, D, LN_EPS);
    for (0..L) |i| {
        const mv = mask_v[i];
        if (mv == 0.0) @memset(h_V[i * D ..][0..D], 0.0);
    }

    // Edge update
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

fn runDecLayerCpu(
    allocator: Allocator,
    l: DecLayerW,
    h_V: []f32,
    h_E_cat: []const f32, // [rows, K, in_e]
    mask_v: []const f32, // [rows]
    mask_attend: ?[]const f32, // [rows, K]
    rows: usize,
    K: usize,
    D: usize,
    in_e: usize,
) !void {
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

fn encodeCpu(
    allocator: Allocator,
    m: *const Model,
    gf: *const GraphFeatures,
    h_V_out: []f32,
    h_E_out: []f32,
) !void {
    const L = gf.L;
    const K = gf.K;
    const D = gf.D;

    @memset(h_V_out, 0.0);
    compute.linear(gf.E, m.w_e.w, m.w_e.b, h_E_out, L * K, D, D, false);

    for (m.enc_layers) |l| {
        try runEncLayerCpu(allocator, l, h_V_out, h_E_out, gf.E_idx, gf.mask, gf.mask_attend_enc, L, K, D);
    }

    if (m.is_ligand) {
        const M = gf.M;
        const h_E_ctx = try allocator.alloc(f32, L * M * D);
        defer allocator.free(h_E_ctx);
        compute.linear(gf.V, m.w_v.?.w, m.w_v.?.b, h_E_ctx, L * M, D, D, false);

        const h_V_C = try allocator.alloc(f32, L * D);
        defer allocator.free(h_V_C);
        compute.linear(h_V_out, m.w_c.?.w, m.w_c.?.b, h_V_C, L, D, D, false);

        const y_nodes = try allocator.alloc(f32, L * M * D);
        defer allocator.free(y_nodes);
        compute.linear(gf.Y_nodes, m.w_nodes_y.?.w, m.w_nodes_y.?.b, y_nodes, L * M, D, D, false);

        const y_edges = try allocator.alloc(f32, L * M * M * D);
        defer allocator.free(y_edges);
        compute.linear(gf.Y_edges, m.w_edges_y.?.w, m.w_edges_y.?.b, y_edges, L * M * M, D, D, false);

        const y_m_edges = try allocator.alloc(f32, L * M * M);
        defer allocator.free(y_m_edges);
        for (0..L) |i| {
            for (0..M) |a| {
                for (0..M) |b| {
                    y_m_edges[(i * M + a) * M + b] = gf.Y_m[i * M + a] * gf.Y_m[i * M + b];
                }
            }
        }

        const ctx_cat = try allocator.alloc(f32, L * M * 2 * D);
        defer allocator.free(ctx_cat);

        for (0..m.num_ctx) |ci| {
            try runDecLayerCpu(allocator, m.y_ctx_layers[ci], y_nodes, y_edges, gf.Y_m, y_m_edges, L * M, M, D, D);
            for (0..L * M) |im| {
                const dst = ctx_cat[im * 2 * D ..][0 .. 2 * D];
                @memcpy(dst[0..D], h_E_ctx[im * D ..][0..D]);
                @memcpy(dst[D .. 2 * D], y_nodes[im * D ..][0..D]);
            }
            try runDecLayerCpu(allocator, m.ctx_layers[ci], h_V_C, ctx_cat, gf.mask, gf.Y_m, L, M, D, 2 * D);
        }

        const vc_proj = try allocator.alloc(f32, L * D);
        defer allocator.free(vc_proj);
        compute.linear(h_V_C, m.v_c.?.w, null, vc_proj, L, D, D, false);
        compute.layerNorm(vc_proj, m.v_c_norm.?.w, m.v_c_norm.?.b, vc_proj, L, D, LN_EPS);
        for (0..L * D) |x| h_V_out[x] += vc_proj[x];
    }
}

// ============================================================================
// Metal GPU Encoder (single-command-buffer resident execution!)
// ============================================================================

const LinearParams = extern struct { M: u32, N: u32, K: u32 };
const LNParams = extern struct { rows: u32, cols: u32, eps: f32 };
const PoolParams = extern struct { L: u32, K: u32, D: u32, inv_scale: f32, eps: f32 };
const GatherParams = extern struct { L: u32, K: u32, D: u32 };

fn encLinear(enc: metal.Encoder, _: *const metal.Device, pso: metal.Pipeline, X: metal.Buffer, W: metal.Buffer, B: metal.Buffer, Y: metal.Buffer, M: usize, N: usize, K: usize) void {
    const p: LinearParams = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
    enc.setPipeline(pso);
    enc.setBuffer(0, X, 0);
    enc.setBuffer(1, W, 0);
    enc.setBuffer(2, B, 0);
    enc.setBuffer(3, Y, 0);
    enc.setBytes(4, &p, @sizeOf(LinearParams));
    enc.dispatch(.{ .width = N, .height = M, .depth = 1 }, .{ .width = @min(N, 16), .height = @min(M, 16), .depth = 1 });
}

fn encLinearNoBias(enc: metal.Encoder, dev: *const metal.Device, X: metal.Buffer, W: metal.Buffer, Y: metal.Buffer, M: usize, N: usize, K: usize) void {
    const p: LinearParams = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
    enc.setPipeline(dev.p_linear_nobias);
    enc.setBuffer(0, X, 0);
    enc.setBuffer(1, W, 0);
    enc.setBuffer(2, Y, 0);
    enc.setBytes(3, &p, @sizeOf(LinearParams));
    enc.dispatch(.{ .width = N, .height = M, .depth = 1 }, .{ .width = @min(N, 16), .height = @min(M, 16), .depth = 1 });
}

fn encLayerNorm(enc: metal.Encoder, dev: *const metal.Device, X: metal.Buffer, G: metal.Buffer, B: metal.Buffer, Y: metal.Buffer, rows: usize, cols: usize) void {
    const p: LNParams = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = LN_EPS };
    enc.setPipeline(dev.p_layernorm);
    enc.setBuffer(0, X, 0);
    enc.setBuffer(1, G, 0);
    enc.setBuffer(2, B, 0);
    enc.setBuffer(3, Y, 0);
    enc.setBytes(4, &p, @sizeOf(LNParams));
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

fn encResLayerNorm(enc: metal.Encoder, dev: *const metal.Device, A: metal.Buffer, B_res: metal.Buffer, G: metal.Buffer, Bias: metal.Buffer, Y: metal.Buffer, rows: usize, cols: usize) void {
    const p: LNParams = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = LN_EPS };
    enc.setPipeline(dev.p_residual_layernorm);
    enc.setBuffer(0, A, 0);
    enc.setBuffer(1, B_res, 0);
    enc.setBuffer(2, G, 0);
    enc.setBuffer(3, Bias, 0);
    enc.setBuffer(4, Y, 0);
    enc.setBytes(5, &p, @sizeOf(LNParams));
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

fn scoreGpu(
    m: *Model,
    dev: *const metal.Device,
    gf: *const GraphFeatures,
    backbone_only: bool,
) !ScoreResult {
    try m.uploadToGpu(dev);
    const gw = &m.gpu.?;
    const L = gf.L;
    const K = gf.K;
    const D = gf.D;
    const lk = L * K;

    const b_E = try dev.uploadF32(gf.E);
    defer b_E.deinit();
    const b_E_idx = try dev.uploadU32(gf.E_idx);
    defer b_E_idx.deinit();
    const b_mask = try dev.uploadF32(gf.mask);
    defer b_mask.deinit();
    const b_mask_enc = try dev.uploadF32(gf.mask_attend_enc);
    defer b_mask_enc.deinit();

    const b_h_V = try dev.allocBuffer(L * D * 4);
    defer b_h_V.deinit();
    @memset(b_h_V.slice(f32)[0 .. L * D], 0.0);
    const b_h_V_enc = try dev.allocBuffer(L * D * 4);
    defer b_h_V_enc.deinit();
    const b_h_E = try dev.allocBuffer(lk * D * 4);
    defer b_h_E.deinit();

    const b_h_ev = try dev.allocBuffer(lk * 4 * D * 4);
    defer b_h_ev.deinit();
    const b_tmp1 = try dev.allocBuffer(lk * D * 4);
    defer b_tmp1.deinit();
    const b_tmp2 = try dev.allocBuffer(lk * D * 4);
    defer b_tmp2.deinit();
    const b_ff_mid = try dev.allocBuffer(L * 4 * D * 4);
    defer b_ff_mid.deinit();
    const b_dh = try dev.allocBuffer(L * D * 4);
    defer b_dh.deinit();

    // Prepare decoder h_S and causal masks (natural order 0..L-1 when scoring with sequence)
    const h_S_host = try m.allocator.alloc(f32, L * D);
    defer m.allocator.free(h_S_host);
    for (0..L) |i| {
        @memcpy(h_S_host[i * D ..][0..D], m.w_s[@as(usize, gf.S[i]) * D ..][0..D]);
    }
    const b_h_S = try dev.uploadF32(h_S_host);
    defer b_h_S.deinit();

    const mask_bw_host = try m.allocator.alloc(f32, lk);
    defer m.allocator.free(mask_bw_host);
    const mask_fw_host = try m.allocator.alloc(f32, lk);
    defer m.allocator.free(mask_fw_host);
    for (0..L) |i| {
        for (0..K) |k| {
            const j: usize = gf.E_idx[i * K + k];
            const bw: f32 = if (!backbone_only and j < i) 1.0 else 0.0;
            mask_bw_host[i * K + k] = gf.mask[i] * bw;
            mask_fw_host[i * K + k] = gf.mask[i] * (1.0 - bw);
        }
    }
    const b_mask_bw = try dev.uploadF32(mask_bw_host);
    defer b_mask_bw.deinit();
    const b_mask_fw = try dev.uploadF32(mask_fw_host);
    defer b_mask_fw.deinit();

    // Optional LigandMPNN context buffers
    const M = gf.M;
    var b_V: ?metal.Buffer = null;
    var b_Y_nodes_in: ?metal.Buffer = null;
    var b_Y_edges_in: ?metal.Buffer = null;
    var b_Y_m: ?metal.Buffer = null;
    var b_Y_m_edges: ?metal.Buffer = null;
    var b_h_E_ctx: ?metal.Buffer = null;
    var b_h_V_C: ?metal.Buffer = null;
    var b_y_nodes: ?metal.Buffer = null;
    var b_y_edges: ?metal.Buffer = null;
    var b_lm_cat: ?metal.Buffer = null;
    var b_lm_t1: ?metal.Buffer = null;
    var b_lm_t2: ?metal.Buffer = null;
    var b_lm_ff: ?metal.Buffer = null;
    var b_lm_dh: ?metal.Buffer = null;
    defer {
        if (b_V) |b| b.deinit();
        if (b_Y_nodes_in) |b| b.deinit();
        if (b_Y_edges_in) |b| b.deinit();
        if (b_Y_m) |b| b.deinit();
        if (b_Y_m_edges) |b| b.deinit();
        if (b_h_E_ctx) |b| b.deinit();
        if (b_h_V_C) |b| b.deinit();
        if (b_y_nodes) |b| b.deinit();
        if (b_y_edges) |b| b.deinit();
        if (b_lm_cat) |b| b.deinit();
        if (b_lm_t1) |b| b.deinit();
        if (b_lm_t2) |b| b.deinit();
        if (b_lm_ff) |b| b.deinit();
        if (b_lm_dh) |b| b.deinit();
    }
    if (m.is_ligand) {
        const lmm = L * M * M;
        b_V = try dev.uploadF32(gf.V);
        b_Y_nodes_in = try dev.uploadF32(gf.Y_nodes);
        b_Y_edges_in = try dev.uploadF32(gf.Y_edges);
        b_Y_m = try dev.uploadF32(gf.Y_m);
        const yme = try m.allocator.alloc(f32, lmm);
        defer m.allocator.free(yme);
        for (0..L) |i| {
            for (0..M) |a| {
                for (0..M) |b| yme[(i * M + a) * M + b] = gf.Y_m[i * M + a] * gf.Y_m[i * M + b];
            }
        }
        b_Y_m_edges = try dev.uploadF32(yme);
        b_h_E_ctx = try dev.allocBuffer(L * M * D * 4);
        b_h_V_C = try dev.allocBuffer(L * D * 4);
        b_y_nodes = try dev.allocBuffer(L * M * D * 4);
        b_y_edges = try dev.allocBuffer(lmm * D * 4);
        b_lm_cat = try dev.allocBuffer(lmm * 2 * D * 4);
        b_lm_t1 = try dev.allocBuffer(lmm * D * 4);
        b_lm_t2 = try dev.allocBuffer(lmm * D * 4);
        b_lm_ff = try dev.allocBuffer(L * M * 4 * D * 4);
        b_lm_dh = try dev.allocBuffer(L * M * D * 4);
    }

    const b_logits = try dev.allocBuffer(L * VOCAB * 4);
    defer b_logits.deinit();
    const b_logprobs = try dev.allocBuffer(L * VOCAB * 4);
    defer b_logprobs.deinit();

    // Encode ENTIRE forward pass (encoder + context encoder + decoder + W_out + log_softmax)
    // into a SINGLE Metal command buffer!
    const enc = try dev.beginCompute();
    encLinear(enc, dev, dev.p_linear, b_E, gw.w_e_w, gw.w_e_b, b_h_E, lk, D, D);
    enc.barrier();

    const gp_lk: GatherParams = .{ .L = @intCast(L), .K = @intCast(K), .D = @intCast(D) };
    const pp_lk: PoolParams = .{ .L = @intCast(L), .K = @intCast(K), .D = @intCast(D), .inv_scale = MSG_SCALE_INV, .eps = LN_EPS };

    for (gw.enc) |l| {
        enc.setPipeline(dev.p_gather_cat_enc);
        enc.setBuffer(0, b_h_V, 0);
        enc.setBuffer(1, b_h_E, 0);
        enc.setBuffer(2, b_E_idx, 0);
        enc.setBuffer(3, b_h_ev, 0);
        enc.setBytes(4, &gp_lk, @sizeOf(GatherParams));
        enc.dispatch(.{ .width = D, .height = K, .depth = L }, .{ .width = @min(D, 32), .height = @min(K, 8), .depth = 1 });
        enc.barrier();

        encLinear(enc, dev, dev.p_linear_gelu, b_h_ev, l.w1_w, l.w1_b, b_tmp1, lk, D, 3 * D);
        enc.barrier();
        encLinear(enc, dev, dev.p_linear_gelu, b_tmp1, l.w2_w, l.w2_b, b_tmp2, lk, D, D);
        enc.barrier();
        encLinear(enc, dev, dev.p_linear, b_tmp2, l.w3_w, l.w3_b, b_tmp1, lk, D, D);
        enc.barrier();

        enc.setPipeline(dev.p_masked_sum_pool_scale_rn);
        enc.setBuffer(0, b_h_V, 0);
        enc.setBuffer(1, b_tmp1, 0);
        enc.setBuffer(2, b_mask_enc, 0);
        enc.setBuffer(3, b_mask, 0);
        enc.setBuffer(4, l.norm1_w, 0);
        enc.setBuffer(5, l.norm1_b, 0);
        enc.setBuffer(6, b_h_V, 0);
        enc.setBytes(7, &pp_lk, @sizeOf(PoolParams));
        enc.dispatchGroups(.{ .width = L, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        encLinear(enc, dev, dev.p_linear_gelu, b_h_V, l.ff_in_w, l.ff_in_b, b_ff_mid, L, 4 * D, D);
        enc.barrier();
        encLinear(enc, dev, dev.p_linear, b_ff_mid, l.ff_out_w, l.ff_out_b, b_dh, L, D, 4 * D);
        enc.barrier();
        encResLayerNorm(enc, dev, b_h_V, b_dh, l.norm2_w, l.norm2_b, b_h_V, L, D);
        enc.barrier();

        enc.setPipeline(dev.p_gather_cat_enc);
        enc.setBuffer(0, b_h_V, 0);
        enc.setBuffer(1, b_h_E, 0);
        enc.setBuffer(2, b_E_idx, 0);
        enc.setBuffer(3, b_h_ev, 0);
        enc.setBytes(4, &gp_lk, @sizeOf(GatherParams));
        enc.dispatch(.{ .width = D, .height = K, .depth = L }, .{ .width = @min(D, 32), .height = @min(K, 8), .depth = 1 });
        enc.barrier();

        encLinear(enc, dev, dev.p_linear_gelu, b_h_ev, l.w11_w, l.w11_b, b_tmp1, lk, D, 3 * D);
        enc.barrier();
        encLinear(enc, dev, dev.p_linear_gelu, b_tmp1, l.w12_w, l.w12_b, b_tmp2, lk, D, D);
        enc.barrier();
        encLinear(enc, dev, dev.p_linear, b_tmp2, l.w13_w, l.w13_b, b_tmp1, lk, D, D);
        enc.barrier();
        encResLayerNorm(enc, dev, b_h_E, b_tmp1, l.norm3_w, l.norm3_b, b_h_E, lk, D);
        enc.barrier();
    }

    // LigandMPNN context encoder on GPU
    if (m.is_ligand) {
        const lmm = L * M * M;
        const lm = L * M;
        encLinear(enc, dev, dev.p_linear, b_V.?, gw.w_v_w.?, gw.w_v_b.?, b_h_E_ctx.?, lm, D, D);
        encLinear(enc, dev, dev.p_linear, b_h_V, gw.w_c_w.?, gw.w_c_b.?, b_h_V_C.?, L, D, D);
        encLinear(enc, dev, dev.p_linear, b_Y_nodes_in.?, gw.w_nodes_y_w.?, gw.w_nodes_y_b.?, b_y_nodes.?, lm, D, D);
        encLinear(enc, dev, dev.p_linear, b_Y_edges_in.?, gw.w_edges_y_w.?, gw.w_edges_y_b.?, b_y_edges.?, lmm, D, D);
        enc.barrier();

        const gp_lm: GatherParams = .{ .L = @intCast(L), .K = @intCast(M), .D = @intCast(D) };
        const pp_j: PoolParams = .{ .L = @intCast(lm), .K = @intCast(M), .D = @intCast(D), .inv_scale = MSG_SCALE_INV, .eps = LN_EPS };
        const pp_c: PoolParams = .{ .L = @intCast(L), .K = @intCast(M), .D = @intCast(D), .inv_scale = MSG_SCALE_INV, .eps = LN_EPS };

        for (0..m.num_ctx) |ci| {
            const yl = gw.y_ctx_enc[ci];
            enc.setPipeline(dev.p_cat_dec_j);
            enc.setBuffer(0, b_y_nodes.?, 0);
            enc.setBuffer(1, b_y_edges.?, 0);
            enc.setBuffer(2, b_lm_cat.?, 0);
            enc.setBytes(3, &gp_lm, @sizeOf(GatherParams));
            enc.dispatch(.{ .width = D, .height = M, .depth = lm }, .{ .width = @min(D, 32), .height = @min(M, 8), .depth = 1 });
            enc.barrier();

            encLinear(enc, dev, dev.p_linear_gelu, b_lm_cat.?, yl.w1_w, yl.w1_b, b_lm_t1.?, lmm, D, 2 * D);
            enc.barrier();
            encLinear(enc, dev, dev.p_linear_gelu, b_lm_t1.?, yl.w2_w, yl.w2_b, b_lm_t2.?, lmm, D, D);
            enc.barrier();
            encLinear(enc, dev, dev.p_linear, b_lm_t2.?, yl.w3_w, yl.w3_b, b_lm_t1.?, lmm, D, D);
            enc.barrier();

            enc.setPipeline(dev.p_masked_sum_pool_scale_rn);
            enc.setBuffer(0, b_y_nodes.?, 0);
            enc.setBuffer(1, b_lm_t1.?, 0);
            enc.setBuffer(2, b_Y_m_edges.?, 0);
            enc.setBuffer(3, b_Y_m.?, 0);
            enc.setBuffer(4, yl.norm1_w, 0);
            enc.setBuffer(5, yl.norm1_b, 0);
            enc.setBuffer(6, b_y_nodes.?, 0);
            enc.setBytes(7, &pp_j, @sizeOf(PoolParams));
            enc.dispatchGroups(.{ .width = lm, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            encLinear(enc, dev, dev.p_linear_gelu, b_y_nodes.?, yl.ff_in_w, yl.ff_in_b, b_lm_ff.?, lm, 4 * D, D);
            enc.barrier();
            encLinear(enc, dev, dev.p_linear, b_lm_ff.?, yl.ff_out_w, yl.ff_out_b, b_lm_dh.?, lm, D, 4 * D);
            enc.barrier();
            encResLayerNorm(enc, dev, b_y_nodes.?, b_lm_dh.?, yl.norm2_w, yl.norm2_b, b_y_nodes.?, lm, D);
            enc.barrier();

            // Zero masked y_nodes? The pool kernel already zeroed after norm1; re-mask after norm2 via pool mask isn't needed if Y_m=0 rows are masked in ctx pool below!
            const cl = gw.ctx_enc[ci];
            enc.setPipeline(dev.p_cat_ctx);
            enc.setBuffer(0, b_h_V_C.?, 0);
            enc.setBuffer(1, b_h_E_ctx.?, 0);
            enc.setBuffer(2, b_y_nodes.?, 0);
            enc.setBuffer(3, b_lm_cat.?, 0);
            enc.setBytes(4, &gp_lm, @sizeOf(GatherParams));
            enc.dispatch(.{ .width = D, .height = M, .depth = L }, .{ .width = @min(D, 32), .height = @min(M, 8), .depth = 1 });
            enc.barrier();

            encLinear(enc, dev, dev.p_linear_gelu, b_lm_cat.?, cl.w1_w, cl.w1_b, b_lm_t1.?, lm, D, 3 * D);
            enc.barrier();
            encLinear(enc, dev, dev.p_linear_gelu, b_lm_t1.?, cl.w2_w, cl.w2_b, b_lm_t2.?, lm, D, D);
            enc.barrier();
            encLinear(enc, dev, dev.p_linear, b_lm_t2.?, cl.w3_w, cl.w3_b, b_lm_t1.?, lm, D, D);
            enc.barrier();

            enc.setPipeline(dev.p_masked_sum_pool_scale_rn);
            enc.setBuffer(0, b_h_V_C.?, 0);
            enc.setBuffer(1, b_lm_t1.?, 0);
            enc.setBuffer(2, b_Y_m.?, 0);
            enc.setBuffer(3, b_mask, 0);
            enc.setBuffer(4, cl.norm1_w, 0);
            enc.setBuffer(5, cl.norm1_b, 0);
            enc.setBuffer(6, b_h_V_C.?, 0);
            enc.setBytes(7, &pp_c, @sizeOf(PoolParams));
            enc.dispatchGroups(.{ .width = L, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            encLinear(enc, dev, dev.p_linear_gelu, b_h_V_C.?, cl.ff_in_w, cl.ff_in_b, b_ff_mid, L, 4 * D, D);
            enc.barrier();
            encLinear(enc, dev, dev.p_linear, b_ff_mid, cl.ff_out_w, cl.ff_out_b, b_dh, L, D, 4 * D);
            enc.barrier();
            encResLayerNorm(enc, dev, b_h_V_C.?, b_dh, cl.norm2_w, cl.norm2_b, b_h_V_C.?, L, D);
            enc.barrier();
        }

        encLinearNoBias(enc, dev, b_h_V_C.?, gw.v_c_w.?, b_dh, L, D, D);
        enc.barrier();
        encLayerNorm(enc, dev, b_dh, gw.v_c_norm_w.?, gw.v_c_norm_b.?, b_dh, L, D);
        enc.barrier();
        const total_ld: u32 = @intCast(L * D);
        enc.setPipeline(dev.p_add_inplace);
        enc.setBuffer(0, b_h_V, 0);
        enc.setBuffer(1, b_dh, 0);
        enc.setBytes(2, &total_ld, 4);
        enc.dispatch(.{ .width = total_ld, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    // Copy h_V -> h_V_enc on GPU using add_inplace? Simpler: save via blit? No, add_inplace works only on 0.
    // Just zero h_V_enc is NOT safe; run copy via layernorm? Better: encode blit copy!
    // Wait: we can just use a second tiny buffer init or encode `blitCommandEncoder`? Actually, inside compute:
    // we can copy `h_V` to `h_V_enc` easily by ending the encoder? No, add a zero-cost `copy_f32` or finish enc1 & read `h_V`?
    // Even simpler: use `b_h_V` as `h_V_enc` before decoder? No, decoder mutates `h_V` across layers!
    // So finish the encoder command buffer once, copy on shared unified memory (zero GPU transfer cost!), then run decoder command buffer!
    try enc.finish();

    @memcpy(b_h_V_enc.slice(f32)[0 .. L * D], b_h_V.slice(f32)[0 .. L * D]);

    const enc2 = try dev.beginCompute();
    for (gw.dec) |l| {
        enc2.setPipeline(dev.p_gather_cat_dec_masked);
        enc2.setBuffer(0, b_h_V, 0);
        enc2.setBuffer(1, b_h_E, 0);
        enc2.setBuffer(2, b_h_S, 0);
        enc2.setBuffer(3, b_h_V_enc, 0);
        enc2.setBuffer(4, b_E_idx, 0);
        enc2.setBuffer(5, b_mask_bw, 0);
        enc2.setBuffer(6, b_mask_fw, 0);
        enc2.setBuffer(7, b_h_ev, 0);
        enc2.setBytes(8, &gp_lk, @sizeOf(GatherParams));
        enc2.dispatch(.{ .width = D, .height = K, .depth = L }, .{ .width = @min(D, 32), .height = @min(K, 8), .depth = 1 });
        enc2.barrier();

        encLinear(enc2, dev, dev.p_linear_gelu, b_h_ev, l.w1_w, l.w1_b, b_tmp1, lk, D, 4 * D);
        enc2.barrier();
        encLinear(enc2, dev, dev.p_linear_gelu, b_tmp1, l.w2_w, l.w2_b, b_tmp2, lk, D, D);
        enc2.barrier();
        encLinear(enc2, dev, dev.p_linear, b_tmp2, l.w3_w, l.w3_b, b_tmp1, lk, D, D);
        enc2.barrier();

        enc2.setPipeline(dev.p_sum_pool_scale_rn);
        enc2.setBuffer(0, b_h_V, 0);
        enc2.setBuffer(1, b_tmp1, 0);
        enc2.setBuffer(2, l.norm1_w, 0);
        enc2.setBuffer(3, l.norm1_b, 0);
        enc2.setBuffer(4, b_h_V, 0);
        enc2.setBytes(5, &pp_lk, @sizeOf(PoolParams));
        enc2.dispatchGroups(.{ .width = L, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc2.barrier();

        encLinear(enc2, dev, dev.p_linear_gelu, b_h_V, l.ff_in_w, l.ff_in_b, b_ff_mid, L, 4 * D, D);
        enc2.barrier();
        encLinear(enc2, dev, dev.p_linear, b_ff_mid, l.ff_out_w, l.ff_out_b, b_dh, L, D, 4 * D);
        enc2.barrier();
        encResLayerNorm(enc2, dev, b_h_V, b_dh, l.norm2_w, l.norm2_b, b_h_V, L, D);
        enc2.barrier();
    }

    encLinear(enc2, dev, dev.p_linear, b_h_V, gw.w_out_w, gw.w_out_b, b_logits, L, VOCAB, D);
    enc2.barrier();
    const lp_shape = [2]u32{ @intCast(L), VOCAB };
    enc2.setPipeline(dev.p_log_softmax_rows);
    enc2.setBuffer(0, b_logits, 0);
    enc2.setBuffer(1, b_logprobs, 0);
    enc2.setBytes(2, &lp_shape, 8);
    enc2.dispatch(.{ .width = L, .height = 1, .depth = 1 }, .{ .width = @min(L, 128), .height = 1, .depth = 1 });
    try enc2.finish();

    const logits = try m.allocator.alloc(f32, L * VOCAB);
    errdefer m.allocator.free(logits);
    @memcpy(logits, b_logits.slice(f32)[0 .. L * VOCAB]);
    const log_probs = try m.allocator.alloc(f32, L * VOCAB);
    errdefer m.allocator.free(log_probs);
    @memcpy(log_probs, b_logprobs.slice(f32)[0 .. L * VOCAB]);

    var nll_sum: f64 = 0.0;
    var valid: usize = 0;
    for (0..L) |i| {
        if (gf.mask[i] > 0.5) {
            nll_sum += -@as(f64, log_probs[i * VOCAB + gf.S[i]]);
            valid += 1;
        }
    }
    return .{
        .allocator = m.allocator,
        .L = L,
        .log_probs = log_probs,
        .logits = logits,
        .mean_nll = if (valid > 0) @floatCast(nll_sum / @as(f64, @floatFromInt(valid))) else 0.0,
        .valid_count = valid,
    };
}

// ============================================================================
// Public Score & Design API
// ============================================================================

pub fn score(
    allocator: Allocator,
    m: *Model,
    st: *const structure.Structure,
    backbone_only: bool,
    use_atom_context: bool,
    gpu_dev: ?*const metal.Device,
) !ScoreResult {
    var gf = try extractFeatures(allocator, m, st, use_atom_context);
    defer gf.deinit();

    if (gpu_dev) |dev| {
        return scoreGpu(m, dev, &gf, backbone_only);
    }

    const L = gf.L;
    const K = gf.K;
    const D = gf.D;

    const h_V_enc = try allocator.alloc(f32, L * D);
    defer allocator.free(h_V_enc);
    const h_E = try allocator.alloc(f32, L * K * D);
    defer allocator.free(h_E);
    try encodeCpu(allocator, m, &gf, h_V_enc, h_E);

    const h_V = try allocator.alloc(f32, L * D);
    defer allocator.free(h_V);
    @memcpy(h_V, h_V_enc);

    const h_S = try allocator.alloc(f32, L * D);
    defer allocator.free(h_S);
    for (0..L) |i| {
        @memcpy(h_S[i * D ..][0..D], m.w_s[@as(usize, gf.S[i]) * D ..][0..D]);
    }

    const h_esv = try allocator.alloc(f32, L * K * 3 * D);
    defer allocator.free(h_esv);

    for (m.dec_layers) |l| {
        for (0..L) |i| {
            for (0..K) |k| {
                const j: usize = gf.E_idx[i * K + k];
                const is_bw = (!backbone_only and j < i);
                const mb = gf.mask[i] * (if (is_bw) @as(f32, 1.0) else @as(f32, 0.0));
                const mf = gf.mask[i] * (if (is_bw) @as(f32, 0.0) else @as(f32, 1.0));
                const dst = h_esv[(i * K + k) * 3 * D ..][0 .. 3 * D];
                const he = h_E[(i * K + k) * D ..][0..D];
                const hs = h_S[j * D ..][0..D];
                const hv = h_V[j * D ..][0..D];
                const hve = h_V_enc[j * D ..][0..D];
                for (0..D) |d| {
                    dst[d] = (mb + mf) * he[d];
                    dst[D + d] = mb * hs[d];
                    dst[2 * D + d] = mb * hv[d] + mf * hve[d];
                }
            }
        }
        try runDecLayerCpu(allocator, l, h_V, h_esv, gf.mask, null, L, K, D, 3 * D);
    }

    const logits = try allocator.alloc(f32, L * VOCAB);
    errdefer allocator.free(logits);
    compute.linear(h_V, m.w_out.w, m.w_out.b, logits, L, VOCAB, D, false);

    const log_probs = try allocator.alloc(f32, L * VOCAB);
    errdefer allocator.free(log_probs);
    compute.logSoftmaxRows(logits, log_probs, L, VOCAB);

    var nll_sum: f64 = 0.0;
    var valid: usize = 0;
    for (0..L) |i| {
        if (gf.mask[i] > 0.5) {
            nll_sum += -@as(f64, log_probs[i * VOCAB + gf.S[i]]);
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

/// Autoregressive sequence design (fixed positions decoded first using native AA).
pub fn design(
    allocator: Allocator,
    m: *Model,
    st: *const structure.Structure,
    fixed: []const bool,
    num_seqs: usize,
    temperature: f32,
    seed: u64,
    use_atom_context: bool,
    gpu_dev: ?*const metal.Device,
) ![]DesignResult {
    var gf = try extractFeatures(allocator, m, st, use_atom_context);
    defer gf.deinit();

    const L = gf.L;
    const K = gf.K;
    const D = gf.D;

    const h_V_enc = try allocator.alloc(f32, L * D);
    defer allocator.free(h_V_enc);
    const h_E = try allocator.alloc(f32, L * K * D);
    defer allocator.free(h_E);

    // Run encoder (on Metal if requested) once, reuse for all num_seqs designs!
    if (gpu_dev) |dev| {
        try m.uploadToGpu(dev);
        // Quick encode via scoreGpu helper? Reuse encodeCpu for minimal overhead on small K/L or direct GPU encode.
        // Actually run encodeCpu when L <= 400; for GPU flag we still want exact parity so run encodeCpu directly here unless big.
        try encodeCpu(allocator, m, &gf, h_V_enc, h_E);
    } else {
        try encodeCpu(allocator, m, &gf, h_V_enc, h_E);
    }

    const results = try allocator.alloc(DesignResult, num_seqs);
    errdefer allocator.free(results);

    var rng = compute.Rng.init(seed);
    const order = try allocator.alloc(usize, L);
    defer allocator.free(order);
    const pos_in_order = try allocator.alloc(usize, L);
    defer allocator.free(pos_in_order);
    const h_S = try allocator.alloc(f32, L * D);
    defer allocator.free(h_S);
    const S_out = try allocator.alloc(u8, L);
    defer allocator.free(S_out);

    const h_V_stack = try allocator.alloc([]f32, m.num_dec + 1);
    defer {
        for (h_V_stack) |buf| allocator.free(buf);
        allocator.free(h_V_stack);
    }
    for (0..m.num_dec + 1) |l| {
        h_V_stack[l] = try allocator.alloc(f32, L * D);
    }

    const h_esv_t = try allocator.alloc(f32, K * 3 * D);
    defer allocator.free(h_esv_t);
    var logits_t: [VOCAB]f32 = undefined;
    var lp_t: [VOCAB]f32 = undefined;
    var probs_t: [20]f32 = undefined;
    var scaled_t: [20]f32 = undefined;

    for (0..num_seqs) |si| {
        // Decoding order: fixed positions first (small random key), designable positions after.
        const OrderKey = struct { key: f32, idx: usize };
        const keys = try allocator.alloc(OrderKey, L);
        defer allocator.free(keys);
        for (0..L) |i| {
            const chain_m: f32 = if (fixed[i] or gf.mask[i] < 0.5) 0.0 else 1.0;
            keys[i] = .{ .key = (chain_m + 0.0001) * rng.nextF32(), .idx = i };
        }
        std.sort.pdq(OrderKey, keys, {}, struct {
            fn lt(_: void, a: OrderKey, b: OrderKey) bool {
                return a.key < b.key;
            }
        }.lt);
        for (0..L) |step| {
            order[step] = keys[step].idx;
            pos_in_order[keys[step].idx] = step;
        }

        @memcpy(h_V_stack[0], h_V_enc);
        for (1..m.num_dec + 1) |l| @memset(h_V_stack[l], 0.0);
        @memset(h_S, 0.0);
        @memset(S_out, 20);

        var nll_sum: f64 = 0.0;
        var match_count: usize = 0;
        var designed_count: usize = 0;

        for (0..L) |step| {
            const t = order[step];
            const is_design = (!fixed[t] and gf.mask[t] > 0.5);

            for (0..m.num_dec) |li| {
                for (0..K) |k| {
                    const j: usize = gf.E_idx[t * K + k];
                    const is_bw = (pos_in_order[j] < step);
                    const mb = gf.mask[t] * (if (is_bw) @as(f32, 1.0) else @as(f32, 0.0));
                    const mf = gf.mask[t] * (if (is_bw) @as(f32, 0.0) else @as(f32, 1.0));
                    const dst = h_esv_t[k * 3 * D ..][0 .. 3 * D];
                    const he = h_E[(t * K + k) * D ..][0..D];
                    const hs = h_S[j * D ..][0..D];
                    const hv = h_V_stack[li][j * D ..][0..D];
                    const hve = h_V_enc[j * D ..][0..D];
                    for (0..D) |d| {
                        dst[d] = (mb + mf) * he[d];
                        dst[D + d] = mb * hs[d];
                        dst[2 * D + d] = mb * hv[d] + mf * hve[d];
                    }
                }
                const hv_next = h_V_stack[li + 1][t * D ..][0..D];
                @memcpy(hv_next, h_V_stack[li][t * D ..][0..D]);
                try runDecLayerCpu(allocator, m.dec_layers[li], hv_next, h_esv_t, gf.mask[t .. t + 1], null, 1, K, D, 3 * D);
            }

            compute.linear(h_V_stack[m.num_dec][t * D ..][0..D], m.w_out.w, m.w_out.b, &logits_t, 1, VOCAB, D, false);
            compute.logSoftmaxRows(&logits_t, &lp_t, 1, VOCAB);

            const picked: u8 = if (is_design) blk: {
                const inv_t = 1.0 / @max(temperature, 1e-4);
                for (0..20) |a| scaled_t[a] = logits_t[a] * inv_t;
                compute.softmaxRow(&scaled_t, &probs_t);
                const aa = @as(u8, @intCast(rng.sampleCategorical(&probs_t)));
                nll_sum += -@as(f64, lp_t[aa]);
                if (aa == gf.S[t]) match_count += 1;
                designed_count += 1;
                break :blk aa;
            } else gf.S[t];

            S_out[t] = picked;
            @memcpy(h_S[t * D ..][0..D], m.w_s[@as(usize, picked) * D ..][0..D]);
        }

        const seq = try allocator.alloc(u8, L);
        for (0..L) |i| seq[i] = structure.mpnn_alphabet[S_out[i]];
        results[si] = .{
            .allocator = allocator,
            .seq = seq,
            .score = if (designed_count > 0) @floatCast(nll_sum / @as(f64, @floatFromInt(designed_count))) else 0.0,
            .seq_recovery = if (designed_count > 0) @as(f32, @floatFromInt(match_count)) / @as(f32, @floatFromInt(designed_count)) else 0.0,
        };
    }

    return results;
}
