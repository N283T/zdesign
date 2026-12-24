//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`). Requires no Xcode SDK, no `metal` CLI tool, and no extra
//! link flags beyond libSystem: MSL shaders are compiled from source at runtime
//! via `newLibraryWithSource:options:error:` with `fastMathEnabled = false` for
//! tight FP32 parity against PyTorch.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

pub const Size = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    BufferAllocFailed,
    PipelineFailed,
    CommandFailed,
};

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

inline fn rt() *const Runtime {
    return &runtime.?;
}

pub inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

pub fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

pub fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn retain(obj: Id) void {
    if (comptime !enabled) return;
    _ = send(fn (Id, Sel) callconv(.c) ?Id)(obj, sel("retain"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: Id,
    ptr: [*]u8,
    len: usize,

    pub fn deinit(self: Buffer) void {
        if (comptime enabled) release(self.obj);
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }

    pub fn writeSlice(self: Buffer, comptime T: type, data: []const T) void {
        const dst = self.slice(T);
        std.debug.assert(data.len <= dst.len);
        @memcpy(dst[0..data.len], data);
    }
};

pub const Pipeline = struct {
    obj: Id,
    max_threads: usize,
    simd_width: usize,

    pub fn deinit(self: Pipeline) void {
        if (comptime enabled) release(self.obj);
    }
};

pub const Encoder = struct {
    cmd: Id,
    enc: Id,
    pool: AutoreleasePool,

    pub fn setPipeline(self: Encoder, pso: Pipeline) void {
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id) callconv(.c) void)(self.enc, sel("setComputePipelineState:"), pso.obj);
    }

    pub fn setBuffer(self: Encoder, idx: usize, buf: Buffer, offset: usize) void {
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(self.enc, sel("setBuffer:offset:atIndex:"), buf.obj, offset, idx);
    }

    pub fn setBytes(self: Encoder, idx: usize, ptr: *const anyopaque, len: usize) void {
        if (comptime !enabled) return;
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(self.enc, sel("setBytes:length:atIndex:"), ptr, len, idx);
    }

    pub fn dispatch(self: Encoder, grid: Size, tg: Size) void {
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.enc, sel("dispatchThreads:threadsPerThreadgroup:"), grid, tg);
    }

    pub fn dispatchGroups(self: Encoder, groups: Size, tg: Size) void {
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, tg);
    }

    pub fn barrier(self: Encoder) void {
        if (comptime !enabled) return;
        // MTLBarrierScopeBuffers = 1
        send(fn (Id, Sel, usize) callconv(.c) void)(self.enc, sel("memoryBarrierWithScope:"), 1);
    }

    pub fn finish(self: Encoder) Error!void {
        if (comptime !enabled) return error.MetalUnavailable;
        send(fn (Id, Sel) callconv(.c) void)(self.enc, sel("endEncoding"));
        send(fn (Id, Sel) callconv(.c) void)(self.cmd, sel("commit"));
        send(fn (Id, Sel) callconv(.c) void)(self.cmd, sel("waitUntilCompleted"));
        const status = send(fn (Id, Sel) callconv(.c) usize)(self.cmd, sel("status"));
        if (status != 4) {
            const err_obj = send(fn (Id, Sel) callconv(.c) ?Id)(self.cmd, sel("error"));
            if (err_obj) |eo| {
                const desc = send(fn (Id, Sel) callconv(.c) ?Id)(eo, sel("localizedDescription"));
                if (desc) |d| {
                    const cstr = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(d, sel("UTF8String"));
                    if (cstr) |s| std.debug.print("Metal error (status={d}): {s}\n", .{ status, s });
                }
            } else {
                std.debug.print("Metal command failed with status={d}\n", .{status});
            }
        }
        release(self.enc);
        release(self.cmd);
        self.pool.pop();
        // MTLCommandBufferStatusCompleted = 4
        if (status != 4) return error.CommandFailed;
    }
};

pub const shaders_source: [:0]const u8 = @embedFile("shaders.metal");

pub const Device = struct {
    obj: Id,
    queue: Id,
    library: Id,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    // Precompiled pipelines for MPNN & Transformer ops.
    p_linear: Pipeline,
    p_linear_gelu: Pipeline,
    p_linear_relu: Pipeline,
    p_linear_res_add: Pipeline,
    p_layernorm: Pipeline,
    p_residual_layernorm: Pipeline,
    p_sum_pool_scale_rn: Pipeline,
    p_masked_sum_pool_scale_rn: Pipeline,
    p_gather_cat_enc: Pipeline,
    p_gather_cat_dec_masked: Pipeline,
    p_cat_dec_j: Pipeline,
    p_cat_ctx: Pipeline,
    p_mha_self: Pipeline,
    p_mha_cross: Pipeline,
    p_softmax_rows: Pipeline,
    p_log_softmax_rows: Pipeline,
    p_add_inplace: Pipeline,
    p_linear_nobias: Pipeline,
    p_silu_gate_dummy: Pipeline,
    p_gemm_sg: Pipeline,
    p_swiglu: Pipeline,
    p_adaln: Pipeline,
    p_mul_sigmoid_add: Pipeline,
    p_mul_sigmoid: Pipeline,
    p_pair_bias_mha: Pipeline,
    p_extract_qk: Pipeline,
    p_gvp_pack_s_cat: Pipeline,
    p_gvp_gate_vout: Pipeline,
    p_gvp_transpose_v: Pipeline,

    pub fn isAvailable() bool {
        if (comptime !enabled) return false;
        return load() != null;
    }

    pub fn open() Error!Device {
        if (comptime !enabled) return error.MetalUnavailable;
        if (load() == null) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse return error.MetalUnavailable;
        errdefer release(dev);

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse return error.MetalUnavailable;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math so FP32 reductions/exp/sqrt match PyTorch tightly.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);

        const src = nsString(shaders_source.ptr) orelse return error.ShaderCompileFailed;
        var err_obj: ?Id = null;
        const library = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err_obj) orelse {
            if (err_obj) |e| {
                const desc = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
                std.debug.print("Metal shader compile error: {s}\n", .{desc});
            }
            return error.ShaderCompileFailed;
        };
        errdefer release(library);

        var self: Device = .{
            .obj = dev,
            .queue = queue,
            .library = library,
            .p_linear = try buildPipeline(dev, library, "linear_f32"),
            .p_linear_gelu = try buildPipeline(dev, library, "linear_gelu_f32"),
            .p_linear_relu = try buildPipeline(dev, library, "linear_relu_f32"),
            .p_linear_res_add = try buildPipeline(dev, library, "linear_res_add_f32"),
            .p_layernorm = try buildPipeline(dev, library, "layernorm_f32"),
            .p_residual_layernorm = try buildPipeline(dev, library, "residual_layernorm_f32"),
            .p_sum_pool_scale_rn = try buildPipeline(dev, library, "sum_pool_scale_rn_f32"),
            .p_masked_sum_pool_scale_rn = try buildPipeline(dev, library, "masked_sum_pool_scale_rn_f32"),
            .p_gather_cat_enc = try buildPipeline(dev, library, "gather_cat_enc_f32"),
            .p_gather_cat_dec_masked = try buildPipeline(dev, library, "gather_cat_dec_masked_f32"),
            .p_cat_dec_j = try buildPipeline(dev, library, "cat_dec_j_f32"),
            .p_cat_ctx = try buildPipeline(dev, library, "cat_ctx_f32"),
            .p_mha_self = try buildPipeline(dev, library, "mha_self_f32"),
            .p_mha_cross = try buildPipeline(dev, library, "mha_cross_f32"),
            .p_softmax_rows = try buildPipeline(dev, library, "softmax_rows_f32"),
            .p_log_softmax_rows = try buildPipeline(dev, library, "log_softmax_rows_f32"),
            .p_add_inplace = try buildPipeline(dev, library, "add_inplace_f32"),
            .p_linear_nobias = try buildPipeline(dev, library, "linear_nobias_f32"),
            .p_silu_gate_dummy = try buildPipeline(dev, library, "gvp_ln_vector_f32"),
            .p_gemm_sg = try buildPipeline(dev, library, "gemm_nt_sg_f32"),
            .p_swiglu = try buildPipeline(dev, library, "swiglu_f32"),
            .p_adaln = try buildPipeline(dev, library, "adaln_f32"),
            .p_mul_sigmoid_add = try buildPipeline(dev, library, "mul_sigmoid_add_f32"),
            .p_mul_sigmoid = try buildPipeline(dev, library, "mul_sigmoid_f32"),
            .p_pair_bias_mha = try buildPipeline(dev, library, "pair_bias_mha_f32"),
            .p_extract_qk = try buildPipeline(dev, library, "extract_qk_f32"),
            .p_gvp_pack_s_cat = try buildPipeline(dev, library, "gvp_pack_s_cat_f32"),
            .p_gvp_gate_vout = try buildPipeline(dev, library, "gvp_gate_vout_f32"),
            .p_gvp_transpose_v = try buildPipeline(dev, library, "gvp_transpose_v_f32"),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        self.name_len = @min(dev_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], dev_name[0..self.name_len]);
        return self;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        self.p_linear.deinit();
        self.p_linear_gelu.deinit();
        self.p_linear_relu.deinit();
        self.p_linear_res_add.deinit();
        self.p_layernorm.deinit();
        self.p_residual_layernorm.deinit();
        self.p_sum_pool_scale_rn.deinit();
        self.p_masked_sum_pool_scale_rn.deinit();
        self.p_gather_cat_enc.deinit();
        self.p_gather_cat_dec_masked.deinit();
        self.p_cat_dec_j.deinit();
        self.p_cat_ctx.deinit();
        self.p_mha_self.deinit();
        self.p_mha_cross.deinit();
        self.p_softmax_rows.deinit();
        self.p_log_softmax_rows.deinit();
        self.p_add_inplace.deinit();
        self.p_linear_nobias.deinit();
        self.p_silu_gate_dummy.deinit();
        self.p_gemm_sg.deinit();
        self.p_swiglu.deinit();
        self.p_adaln.deinit();
        self.p_mul_sigmoid_add.deinit();
        self.p_mul_sigmoid.deinit();
        self.p_pair_bias_mha.deinit();
        self.p_extract_qk.deinit();
        self.p_gvp_pack_s_cat.deinit();
        self.p_gvp_gate_vout.deinit();
        self.p_gvp_transpose_v.deinit();
        release(self.library);
        release(self.queue);
        release(self.obj);
        self.* = undefined;
    }

    fn buildPipeline(dev: Id, library: Id, fn_name: [:0]const u8) Error!Pipeline {
        const ns_name = nsString(fn_name.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(library, sel("newFunctionWithName:"), ns_name) orelse return error.PipelineFailed;
        defer release(func);
        var err_obj: ?Id = null;
        const pso = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(dev, sel("newComputePipelineStateWithFunction:error:"), func, &err_obj) orelse {
            if (err_obj) |e| {
                const desc = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
                std.debug.print("Metal pipeline '{s}' error: {s}\n", .{ fn_name, desc });
            }
            return error.PipelineFailed;
        };
        const max_t = send(fn (Id, Sel) callconv(.c) usize)(pso, sel("maxTotalThreadsPerThreadgroup"));
        const simd_w = send(fn (Id, Sel) callconv(.c) usize)(pso, sel("threadExecutionWidth"));
        return .{ .obj = pso, .max_threads = max_t, .simd_width = simd_w };
    }

    pub fn allocBuffer(self: *const Device, byte_len: usize) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const aligned = @max(@as(usize, 16), byte_len);
        // MTLResourceStorageModeShared = 0 (Apple Silicon unified memory!)
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj, sel("newBufferWithLength:options:"), aligned, 0) orelse return error.BufferAllocFailed;
        const ptr = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.BufferAllocFailed;
        };
        return .{ .obj = obj, .ptr = ptr, .len = aligned };
    }

    pub fn uploadF32(self: *const Device, data: []const f32) Error!Buffer {
        const buf = try self.allocBuffer(data.len * 4);
        buf.writeSlice(f32, data);
        return buf;
    }

    pub fn uploadU32(self: *const Device, data: []const u32) Error!Buffer {
        const buf = try self.allocBuffer(data.len * 4);
        buf.writeSlice(u32, data);
        return buf;
    }

    pub fn beginCompute(self: *const Device) Error!Encoder {
        if (comptime !enabled) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        const cmd = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBuffer")) orelse {
            pool.pop();
            return error.CommandFailed;
        };
        retain(cmd);
        const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cmd, sel("computeCommandEncoder")) orelse {
            release(cmd);
            pool.pop();
            return error.CommandFailed;
        };
        retain(enc);
        return .{ .cmd = cmd, .enc = enc, .pool = pool };
    }
};
