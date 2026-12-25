//! Unified GPU compute abstraction over Apple Metal (`metal.zig`) and
//! NVIDIA CUDA (`cuda.zig`). Models encode kernels through this single API
//! without backend-specific branching.

const std = @import("std");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const DeviceChoice = enum {
    auto,
    metal,
    cuda,
    cpu,
};

pub const Backend = enum {
    metal,
    cuda,
};

pub const Size = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const Error = error{
    MetalUnavailable,
    CudaUnavailable,
    GpuUnavailable,
    ShaderCompileFailed,
    BufferAllocFailed,
    PipelineFailed,
    CommandFailed,
};

pub const Buffer = union(Backend) {
    metal: metal.Buffer,
    cuda: cuda.Buffer,

    pub fn deinit(self: Buffer) void {
        switch (self) {
            .metal => |b| b.deinit(),
            .cuda => |b| b.deinit(),
        }
    }

    pub fn slice(self: *Buffer, comptime T: type) []T {
        return switch (self.*) {
            .metal => |b| b.slice(T),
            .cuda => |*b| b.slice(T),
        };
    }

    pub fn writeSlice(self: Buffer, comptime T: type, data: []const T) void {
        switch (self) {
            .metal => |b| b.writeSlice(T, data),
            .cuda => |b| b.writeSlice(T, data),
        }
    }

    pub fn readSlice(self: Buffer, comptime T: type, dst: []T) void {
        switch (self) {
            .metal => |b| @memcpy(dst, b.slice(T)[0..dst.len]),
            .cuda => |b| b.readSlice(T, dst),
        }
    }

    pub fn syncToDevice(self: *Buffer) void {
        switch (self.*) {
            .metal => {},
            .cuda => |*b| b.syncToDevice(),
        }
    }

    pub fn syncFromDevice(self: *Buffer) void {
        switch (self.*) {
            .metal => {},
            .cuda => |*b| b.syncFromDevice(),
        }
    }

    pub fn zero(self: Buffer, byte_len: usize) void {
        switch (self) {
            .metal => |b| @memset(b.ptr[0..@min(byte_len, b.len)], 0),
            .cuda => |b| b.zero(byte_len),
        }
    }

    pub fn copyFrom(self: Buffer, src: Buffer, byte_len: usize) void {
        switch (self) {
            .metal => |b| {
                const s = src.metal;
                const n = @min(byte_len, @min(b.len, s.len));
                @memcpy(b.ptr[0..n], s.ptr[0..n]);
            },
            .cuda => |b| b.copyFrom(src.cuda, byte_len),
        }
    }
};

pub const Pipeline = union(Backend) {
    metal: metal.Pipeline,
    cuda: cuda.Pipeline,
};

pub const Encoder = union(Backend) {
    metal: metal.Encoder,
    cuda: cuda.Encoder,

    pub fn setPipeline(self: Encoder, pso: Pipeline) void {
        switch (self) {
            .metal => |e| e.setPipeline(pso.metal),
            .cuda => |e| e.setPipeline(pso.cuda),
        }
    }

    pub fn setBuffer(self: Encoder, idx: usize, buf: Buffer, offset: usize) void {
        switch (self) {
            .metal => |e| e.setBuffer(idx, buf.metal, offset),
            .cuda => |e| e.setBuffer(idx, buf.cuda, offset),
        }
    }

    pub fn setBytes(self: Encoder, idx: usize, ptr: *const anyopaque, len: usize) void {
        switch (self) {
            .metal => |e| e.setBytes(idx, ptr, len),
            .cuda => |e| e.setBytes(idx, ptr, len),
        }
    }

    pub fn dispatch(self: Encoder, grid: Size, tg: Size) void {
        switch (self) {
            .metal => |e| e.dispatch(
                .{ .width = grid.width, .height = grid.height, .depth = grid.depth },
                .{ .width = tg.width, .height = tg.height, .depth = tg.depth },
            ),
            .cuda => |e| e.dispatch(
                .{ .width = grid.width, .height = grid.height, .depth = grid.depth },
                .{ .width = tg.width, .height = tg.height, .depth = tg.depth },
            ),
        }
    }

    pub fn dispatchGroups(self: Encoder, groups: Size, tg: Size) void {
        switch (self) {
            .metal => |e| e.dispatchGroups(
                .{ .width = groups.width, .height = groups.height, .depth = groups.depth },
                .{ .width = tg.width, .height = tg.height, .depth = tg.depth },
            ),
            .cuda => |e| e.dispatchGroups(
                .{ .width = groups.width, .height = groups.height, .depth = groups.depth },
                .{ .width = tg.width, .height = tg.height, .depth = tg.depth },
            ),
        }
    }

    pub fn barrier(self: Encoder) void {
        switch (self) {
            .metal => |e| e.barrier(),
            .cuda => |e| e.barrier(),
        }
    }

    pub fn finish(self: Encoder) Error!void {
        switch (self) {
            .metal => |e| e.finish() catch |err| return mapMetalErr(err),
            .cuda => |e| e.finish() catch |err| return mapCudaErr(err),
        }
    }
};

fn mapMetalErr(err: metal.Error) Error {
    return switch (err) {
        error.MetalUnavailable => error.MetalUnavailable,
        error.ShaderCompileFailed => error.ShaderCompileFailed,
        error.BufferAllocFailed => error.BufferAllocFailed,
        error.PipelineFailed => error.PipelineFailed,
        error.CommandFailed => error.CommandFailed,
    };
}

fn mapCudaErr(err: cuda.Error) Error {
    return switch (err) {
        error.CudaUnavailable => error.CudaUnavailable,
        error.ShaderCompileFailed => error.ShaderCompileFailed,
        error.BufferAllocFailed => error.BufferAllocFailed,
        error.PipelineFailed => error.PipelineFailed,
        error.CommandFailed => error.CommandFailed,
    };
}

pub const Device = struct {
    impl: union(Backend) {
        metal: metal.Device,
        cuda: cuda.Device,
    },

    // Precompiled pipelines mirroring metal.Device / cuda.Device.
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
        return metal.Device.isAvailable() or cuda.Device.isAvailable();
    }

    pub fn open(choice: DeviceChoice) Error!Device {
        return switch (choice) {
            .cpu => error.GpuUnavailable,
            .metal => openMetal(),
            .cuda => openCuda(),
            .auto => blk: {
                if (metal.enabled) {
                    if (openMetal()) |d| break :blk d else |_| {}
                }
                if (cuda.enabled) {
                    if (openCuda()) |d| break :blk d else |_| {}
                }
                break :blk error.GpuUnavailable;
            },
        };
    }

    fn openMetal() Error!Device {
        const d = metal.Device.open() catch |err| return mapMetalErr(err);
        return .{
            .impl = .{ .metal = d },
            .p_linear = .{ .metal = d.p_linear },
            .p_linear_gelu = .{ .metal = d.p_linear_gelu },
            .p_linear_relu = .{ .metal = d.p_linear_relu },
            .p_linear_res_add = .{ .metal = d.p_linear_res_add },
            .p_layernorm = .{ .metal = d.p_layernorm },
            .p_residual_layernorm = .{ .metal = d.p_residual_layernorm },
            .p_sum_pool_scale_rn = .{ .metal = d.p_sum_pool_scale_rn },
            .p_masked_sum_pool_scale_rn = .{ .metal = d.p_masked_sum_pool_scale_rn },
            .p_gather_cat_enc = .{ .metal = d.p_gather_cat_enc },
            .p_gather_cat_dec_masked = .{ .metal = d.p_gather_cat_dec_masked },
            .p_cat_dec_j = .{ .metal = d.p_cat_dec_j },
            .p_cat_ctx = .{ .metal = d.p_cat_ctx },
            .p_mha_self = .{ .metal = d.p_mha_self },
            .p_mha_cross = .{ .metal = d.p_mha_cross },
            .p_softmax_rows = .{ .metal = d.p_softmax_rows },
            .p_log_softmax_rows = .{ .metal = d.p_log_softmax_rows },
            .p_add_inplace = .{ .metal = d.p_add_inplace },
            .p_linear_nobias = .{ .metal = d.p_linear_nobias },
            .p_silu_gate_dummy = .{ .metal = d.p_silu_gate_dummy },
            .p_gemm_sg = .{ .metal = d.p_gemm_sg },
            .p_swiglu = .{ .metal = d.p_swiglu },
            .p_adaln = .{ .metal = d.p_adaln },
            .p_mul_sigmoid_add = .{ .metal = d.p_mul_sigmoid_add },
            .p_mul_sigmoid = .{ .metal = d.p_mul_sigmoid },
            .p_pair_bias_mha = .{ .metal = d.p_pair_bias_mha },
            .p_extract_qk = .{ .metal = d.p_extract_qk },
            .p_gvp_pack_s_cat = .{ .metal = d.p_gvp_pack_s_cat },
            .p_gvp_gate_vout = .{ .metal = d.p_gvp_gate_vout },
            .p_gvp_transpose_v = .{ .metal = d.p_gvp_transpose_v },
        };
    }

    fn openCuda() Error!Device {
        const d = cuda.Device.open() catch |err| return mapCudaErr(err);
        return .{
            .impl = .{ .cuda = d },
            .p_linear = .{ .cuda = d.p_linear },
            .p_linear_gelu = .{ .cuda = d.p_linear_gelu },
            .p_linear_relu = .{ .cuda = d.p_linear_relu },
            .p_linear_res_add = .{ .cuda = d.p_linear_res_add },
            .p_layernorm = .{ .cuda = d.p_layernorm },
            .p_residual_layernorm = .{ .cuda = d.p_residual_layernorm },
            .p_sum_pool_scale_rn = .{ .cuda = d.p_sum_pool_scale_rn },
            .p_masked_sum_pool_scale_rn = .{ .cuda = d.p_masked_sum_pool_scale_rn },
            .p_gather_cat_enc = .{ .cuda = d.p_gather_cat_enc },
            .p_gather_cat_dec_masked = .{ .cuda = d.p_gather_cat_dec_masked },
            .p_cat_dec_j = .{ .cuda = d.p_cat_dec_j },
            .p_cat_ctx = .{ .cuda = d.p_cat_ctx },
            .p_mha_self = .{ .cuda = d.p_mha_self },
            .p_mha_cross = .{ .cuda = d.p_mha_cross },
            .p_softmax_rows = .{ .cuda = d.p_softmax_rows },
            .p_log_softmax_rows = .{ .cuda = d.p_log_softmax_rows },
            .p_add_inplace = .{ .cuda = d.p_add_inplace },
            .p_linear_nobias = .{ .cuda = d.p_linear_nobias },
            .p_silu_gate_dummy = .{ .cuda = d.p_silu_gate_dummy },
            .p_gemm_sg = .{ .cuda = d.p_gemm_sg },
            .p_swiglu = .{ .cuda = d.p_swiglu },
            .p_adaln = .{ .cuda = d.p_adaln },
            .p_mul_sigmoid_add = .{ .cuda = d.p_mul_sigmoid_add },
            .p_mul_sigmoid = .{ .cuda = d.p_mul_sigmoid },
            .p_pair_bias_mha = .{ .cuda = d.p_pair_bias_mha },
            .p_extract_qk = .{ .cuda = d.p_extract_qk },
            .p_gvp_pack_s_cat = .{ .cuda = d.p_gvp_pack_s_cat },
            .p_gvp_gate_vout = .{ .cuda = d.p_gvp_gate_vout },
            .p_gvp_transpose_v = .{ .cuda = d.p_gvp_transpose_v },
        };
    }

    pub fn backend(self: *const Device) Backend {
        return std.meta.activeTag(self.impl);
    }

    pub fn name(self: *const Device) []const u8 {
        return switch (self.impl) {
            .metal => |*d| d.name(),
            .cuda => |*d| d.name(),
        };
    }

    pub fn deinit(self: *Device) void {
        switch (self.impl) {
            .metal => |*d| d.deinit(),
            .cuda => |*d| d.deinit(),
        }
    }

    pub fn allocBuffer(self: *const Device, byte_len: usize) Error!Buffer {
        return switch (self.impl) {
            .metal => |*d| .{ .metal = d.allocBuffer(byte_len) catch |err| return mapMetalErr(err) },
            .cuda => |*d| .{ .cuda = d.allocBuffer(byte_len) catch |err| return mapCudaErr(err) },
        };
    }

    pub fn uploadF32(self: *const Device, data: []const f32) Error!Buffer {
        return switch (self.impl) {
            .metal => |*d| .{ .metal = d.uploadF32(data) catch |err| return mapMetalErr(err) },
            .cuda => |*d| .{ .cuda = d.uploadF32(data) catch |err| return mapCudaErr(err) },
        };
    }

    pub fn uploadU32(self: *const Device, data: []const u32) Error!Buffer {
        return switch (self.impl) {
            .metal => |*d| .{ .metal = d.uploadU32(data) catch |err| return mapMetalErr(err) },
            .cuda => |*d| .{ .cuda = d.uploadU32(data) catch |err| return mapCudaErr(err) },
        };
    }

    pub fn beginCompute(self: *const Device) Error!Encoder {
        return switch (self.impl) {
            .metal => |*d| .{ .metal = d.beginCompute() catch |err| return mapMetalErr(err) },
            .cuda => |*d| .{ .cuda = d.beginCompute() catch |err| return mapCudaErr(err) },
        };
    }
};
