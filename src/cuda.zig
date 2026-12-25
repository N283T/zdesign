//! Self-contained NVIDIA CUDA Driver + NVRTC (+ optional cuBLAS) compute layer
//! loaded via `dlopen` at runtime. Requires no CUDA SDK or `nvcc` at build time
//! and links only libc on GNU Linux. CUDA C++ kernels are compiled to PTX at
//! runtime via NVRTC and cached on disk under `$XDG_CACHE_HOME/zdesign` (or
//! `~/.cache/zdesign`).

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const Size = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    BufferAllocFailed,
    PipelineFailed,
    CommandFailed,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
pub const CUfunction = *anyopaque;
pub const CUstream = *anyopaque;
pub const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;
const cublasHandle_t = *anyopaque;
const cublasStatus_t = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;

const CublasRuntime = struct {
    create: *const fn (*?cublasHandle_t) callconv(.c) cublasStatus_t,
    destroy: *const fn (cublasHandle_t) callconv(.c) cublasStatus_t,
    setStream: *const fn (cublasHandle_t, CUstream) callconv(.c) cublasStatus_t,
    sgemm: *const fn (
        cublasHandle_t,
        c_int, // transa
        c_int, // transb
        c_int, // m
        c_int, // n
        c_int, // k
        *const f32, // alpha
        CUdeviceptr, // A
        c_int, // lda
        CUdeviceptr, // B
        c_int, // ldb
        *const f32, // beta
        CUdeviceptr, // C
        c_int, // ldc
    ) callconv(.c) cublasStatus_t,
};

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuFuncGetAttribute: *const fn (*c_int, c_int, CUfunction) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoD: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemcpyDtoD: *const fn (CUdeviceptr, CUdeviceptr, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    // NVRTC
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
    // Optional cuBLAS
    cublas: ?CublasRuntime,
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

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadCublas() ?CublasRuntime {
    const h = dlopenAny(&.{
        "libcublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublas.so",
        "/usr/lib/aarch64-linux-gnu/libcublas.so",
    }) orelse return null;
    return .{
        .create = sym(@FieldType(CublasRuntime, "create"), h, "cublasCreate_v2") orelse return null,
        .destroy = sym(@FieldType(CublasRuntime, "destroy"), h, "cublasDestroy_v2") orelse return null,
        .setStream = sym(@FieldType(CublasRuntime, "setStream"), h, "cublasSetStream_v2") orelse return null,
        .sgemm = sym(@FieldType(CublasRuntime, "sgemm"), h, "cublasSgemm_v2") orelse return null,
    };
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    // Best-effort global preload of libnvrtc-builtins so NVRTC can resolve it under non-FHS loaders.
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuFuncGetAttribute = sym(@FieldType(Runtime, "cuFuncGetAttribute"), cu, "cuFuncGetAttribute") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemsetD8Async = sym(@FieldType(Runtime, "cuMemsetD8Async"), cu, "cuMemsetD8Async") orelse return null,
        .cuMemcpyHtoD = sym(@FieldType(Runtime, "cuMemcpyHtoD"), cu, "cuMemcpyHtoD_v2") orelse return null,
        .cuMemcpyDtoH = sym(@FieldType(Runtime, "cuMemcpyDtoH"), cu, "cuMemcpyDtoH_v2") orelse return null,
        .cuMemcpyDtoD = sym(@FieldType(Runtime, "cuMemcpyDtoD"), cu, "cuMemcpyDtoD_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
        .cublas = loadCublas(),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

/// Pure VRAM buffer with an optional lazily-allocated host shadow for callers
/// that stage inputs/outputs via `slice()`. Weight buffers uploaded via
/// `uploadF32` / `uploadU32` never allocate a host shadow.
pub const Buffer = struct {
    ptr: CUdeviceptr,
    len: usize,
    stream: CUstream,
    host: ?[]align(16) u8 = null,

    pub fn deinit(self: Buffer) void {
        if (comptime enabled) {
            if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
        }
        if (self.host) |h| {
            std.heap.page_allocator.free(h);
        }
    }

    fn ensureHost(self: *Buffer) []align(16) u8 {
        if (self.host) |h| return h;
        const h = std.heap.page_allocator.alignedAlloc(u8, .@"16", self.len) catch @panic("CUDA host shadow OOM");
        self.host = h;
        return h;
    }

    pub fn slice(self: *Buffer, comptime T: type) []T {
        const h = self.ensureHost();
        const p: [*]T = @ptrCast(@alignCast(h.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }

    pub fn writeSlice(self: Buffer, comptime T: type, data: []const T) void {
        if (comptime !enabled) return;
        const bytes = data.len * @sizeOf(T);
        std.debug.assert(bytes <= self.len);
        if (bytes == 0) return;
        _ = rt().cuMemcpyHtoD(self.ptr, @ptrCast(data.ptr), bytes);
    }

    pub fn readSlice(self: Buffer, comptime T: type, dst: []T) void {
        if (comptime !enabled) return;
        const bytes = dst.len * @sizeOf(T);
        std.debug.assert(bytes <= self.len);
        if (bytes == 0) return;
        _ = rt().cuMemcpyDtoH(@ptrCast(dst.ptr), self.ptr, bytes);
    }

    pub fn syncToDevice(self: *Buffer) void {
        if (comptime !enabled) return;
        const h = self.host orelse return;
        if (self.len == 0) return;
        _ = rt().cuMemcpyHtoD(self.ptr, h.ptr, self.len);
    }

    pub fn syncFromDevice(self: *Buffer) void {
        if (comptime !enabled) return;
        const h = self.ensureHost();
        if (self.len == 0) return;
        _ = rt().cuMemcpyDtoH(h.ptr, self.ptr, self.len);
    }

    pub fn zero(self: Buffer, byte_len: usize) void {
        if (comptime !enabled) return;
        const n = @min(byte_len, self.len);
        if (n == 0) return;
        _ = rt().cuMemsetD8Async(self.ptr, 0, n, self.stream);
        _ = rt().cuStreamSynchronize(self.stream);
    }

    pub fn copyFrom(self: Buffer, src: Buffer, byte_len: usize) void {
        if (comptime !enabled) return;
        const n = @min(byte_len, @min(self.len, src.len));
        if (n == 0) return;
        _ = rt().cuMemcpyDtoD(self.ptr, src.ptr, n);
    }
};

pub const PipelineKind = enum {
    generic,
    gemm_sg,
    linear,
    linear_nobias,
    linear_gelu,
    linear_relu,
    linear_res_add,
};

pub const Pipeline = struct {
    func: CUfunction,
    max_threads: usize,
    kind: PipelineKind = .generic,

    pub fn deinit(_: Pipeline) void {}
};

const GemmParams = extern struct { M: u32, N: u32, K: u32, flags: u32 };
const LinearParams = extern struct { M: u32, N: u32, K: u32 };

pub const EncoderState = struct {
    pub const max_args = 16;
    pub const slot_bytes = 64;

    pipe: ?Pipeline = null,
    slots: [max_args][slot_bytes]u8 align(16) = undefined,
    failed: bool = false,
};

pub const Encoder = struct {
    dev: *const Device,
    st: *EncoderState,

    pub fn setPipeline(self: Encoder, pso: Pipeline) void {
        self.st.pipe = pso;
    }

    pub fn setBuffer(self: Encoder, idx: usize, buf: Buffer, offset: usize) void {
        const addr: CUdeviceptr = buf.ptr + offset;
        @memcpy(self.st.slots[idx][0..@sizeOf(CUdeviceptr)], std.mem.asBytes(&addr));
    }

    pub fn setBytes(self: Encoder, idx: usize, ptr: *const anyopaque, len: usize) void {
        std.debug.assert(len <= EncoderState.slot_bytes);
        const src: [*]const u8 = @ptrCast(ptr);
        @memcpy(self.st.slots[idx][0..len], src[0..len]);
    }

    fn slotPtr(self: Encoder, idx: usize) CUdeviceptr {
        return std.mem.bytesToValue(CUdeviceptr, self.st.slots[idx][0..@sizeOf(CUdeviceptr)]);
    }

    fn tryCublasGemm(self: Encoder, x_ptr: CUdeviceptr, w_ptr: CUdeviceptr, b_ptr: CUdeviceptr, y_ptr: CUdeviceptr, m: u32, n: u32, k: u32, flags: u32) bool {
        if (comptime !enabled) return false;
        const h = self.dev.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const has_bias = (flags & 1) != 0;
        const accum = (flags & 2) != 0;
        const act = (flags >> 2) & 3;
        // If accumulating with activation, activation applies only to X@W^T+B before adding to Y,
        // so let the fused CUDA kernel handle that case.
        if (accum and act != 0) return false;
        if (m == 0 or n == 0 or k == 0) return true;

        const alpha: f32 = 1.0;
        const beta: f32 = if (accum) 1.0 else 0.0;
        const res = cb.sgemm(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            w_ptr,
            @intCast(k),
            x_ptr,
            @intCast(k),
            &beta,
            y_ptr,
            @intCast(n),
        );
        if (res != CUBLAS_STATUS_SUCCESS) return false;

        if (has_bias or act != 0) {
            const ep_flags: u32 = flags & ~@as(u32, 2); // accum already done by beta=1
            const ep_p: GemmParams = .{ .M = m, .N = n, .K = k, .flags = ep_flags };
            var ep_slots: [3][EncoderState.slot_bytes]u8 align(16) = undefined;
            @memcpy(ep_slots[0][0..@sizeOf(CUdeviceptr)], std.mem.asBytes(&y_ptr));
            @memcpy(ep_slots[1][0..@sizeOf(CUdeviceptr)], std.mem.asBytes(&b_ptr));
            @memcpy(ep_slots[2][0..@sizeOf(GemmParams)], std.mem.asBytes(&ep_p));
            var ptrs = [_]?*anyopaque{ &ep_slots[0], &ep_slots[1], &ep_slots[2] };
            const total: usize = @as(usize, m) * @as(usize, n);
            const blocks: c_uint = @intCast((total + 255) / 256);
            const kres = rt().cuLaunchKernel(
                self.dev.p_gemm_epilogue.func,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.dev.stream,
                &ptrs,
                null,
            );
            if (kres != CU_SUCCESS) {
                std.debug.print("CUDA gemm_epilogue_f32 launch failed: {s}\n", .{cuErrText(kres)});
                self.st.failed = true;
            }
        }
        return true;
    }

    fn launchRaw(self: Encoder, func: CUfunction, groups: Size, tg: Size) void {
        if (comptime !enabled) return;
        if (groups.width == 0 or groups.height == 0 or groups.depth == 0) return;
        var ptrs: [EncoderState.max_args]?*anyopaque = undefined;
        for (&ptrs, &self.st.slots) |*dst, *s| dst.* = s;
        const res = rt().cuLaunchKernel(
            func,
            @intCast(groups.width),
            @intCast(groups.height),
            @intCast(groups.depth),
            @intCast(@max(tg.width, 1)),
            @intCast(@max(tg.height, 1)),
            @intCast(@max(tg.depth, 1)),
            0,
            self.dev.stream,
            &ptrs,
            null,
        );
        if (res != CU_SUCCESS and !self.st.failed) {
            std.debug.print("CUDA cuLaunchKernel failed: {s}\n", .{cuErrText(res)});
            self.st.failed = true;
        }
    }

    /// Dispatch by total thread count (matching Metal's `dispatchThreads:threadsPerThreadgroup:`).
    pub fn dispatch(self: Encoder, grid: Size, tg: Size) void {
        if (comptime !enabled) return;
        const p = self.st.pipe orelse return;
        if (self.dev.cublas_handle != null) {
            switch (p.kind) {
                .linear, .linear_gelu, .linear_relu, .linear_res_add => {
                    const lp = std.mem.bytesToValue(LinearParams, self.st.slots[4][0..@sizeOf(LinearParams)]);
                    if (@as(u64, lp.M) * lp.N * lp.K >= 4096) {
                        const flags: u32 = switch (p.kind) {
                            .linear => 1,
                            .linear_relu => 1 | (1 << 2),
                            .linear_gelu => 1 | (2 << 2),
                            .linear_res_add => 1 | 2,
                            else => 0,
                        };
                        if (self.tryCublasGemm(self.slotPtr(0), self.slotPtr(1), self.slotPtr(2), self.slotPtr(3), lp.M, lp.N, lp.K, flags)) return;
                    }
                },
                .linear_nobias => {
                    const lp = std.mem.bytesToValue(LinearParams, self.st.slots[3][0..@sizeOf(LinearParams)]);
                    if (@as(u64, lp.M) * lp.N * lp.K >= 4096) {
                        if (self.tryCublasGemm(self.slotPtr(0), self.slotPtr(1), 0, self.slotPtr(2), lp.M, lp.N, lp.K, 0)) return;
                    }
                },
                else => {},
            }
        }
        const bx = @max(tg.width, 1);
        const by = @max(tg.height, 1);
        const bz = @max(tg.depth, 1);
        const groups: Size = .{
            .width = (grid.width + bx - 1) / bx,
            .height = (grid.height + by - 1) / by,
            .depth = (grid.depth + bz - 1) / bz,
        };
        self.launchRaw(p.func, groups, .{ .width = bx, .height = by, .depth = bz });
    }

    /// Dispatch by threadgroup/block count (matching Metal's `dispatchThreadgroups:threadsPerThreadgroup:`).
    pub fn dispatchGroups(self: Encoder, groups: Size, tg: Size) void {
        if (comptime !enabled) return;
        const p = self.st.pipe orelse return;
        if (p.kind == .gemm_sg and self.dev.cublas_handle != null) {
            const gp = std.mem.bytesToValue(GemmParams, self.st.slots[4][0..@sizeOf(GemmParams)]);
            if (self.tryCublasGemm(self.slotPtr(0), self.slotPtr(1), self.slotPtr(2), self.slotPtr(3), gp.M, gp.N, gp.K, gp.flags)) return;
        }
        self.launchRaw(p.func, groups, tg);
    }

    pub fn barrier(_: Encoder) void {
        // Operations enqueued on a single CUDA stream execute strictly in order.
    }

    pub fn finish(self: Encoder) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const res = rt().cuStreamSynchronize(self.dev.stream);
        if (res != CU_SUCCESS) {
            std.debug.print("CUDA cuStreamSynchronize failed: {s}\n", .{cuErrText(res)});
            return error.CommandFailed;
        }
        if (self.st.failed) return error.CommandFailed;
    }
};

pub const shaders_source: [:0]const u8 = @embedFile("shaders.cu");

pub const Device = struct {
    dev: CUdevice,
    cu_ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    cublas_handle: ?cublasHandle_t = null,
    enc_state: *EncoderState,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    // Precompiled pipelines mirroring metal.Device.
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
    p_gemm_epilogue: Pipeline,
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
        const r = load() orelse return false;
        if (r.cuInit(0) != CU_SUCCESS) return false;
        var count: c_int = 0;
        return r.cuDeviceGetCount(&count) == CU_SUCCESS and count > 0;
    }

    pub fn open() Error!Device {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = load() orelse return error.CudaUnavailable;
        if (r.cuInit(0) != CU_SUCCESS) return error.CudaUnavailable;
        var count: c_int = 0;
        if (r.cuDeviceGetCount(&count) != CU_SUCCESS or count <= 0) return error.CudaUnavailable;

        var dev: CUdevice = 0;
        if (r.cuDeviceGet(&dev, 0) != CU_SUCCESS) return error.CudaUnavailable;
        var cu_ctx: ?CUcontext = null;
        if (r.cuDevicePrimaryCtxRetain(&cu_ctx, dev) != CU_SUCCESS or cu_ctx == null) return error.CudaUnavailable;
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        if (r.cuCtxSetCurrent(cu_ctx) != CU_SUCCESS) return error.CudaUnavailable;

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const ptx = try compilePtx(r, shaders_source, cc_major, cc_minor);
        defer std.heap.page_allocator.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        const lres = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (lres != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            const msg = std.mem.sliceTo(err_log[0..log_len], 0);
            std.debug.print("CUDA PTX load failed ({s}): {s}\n", .{ cuErrText(lres), msg });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        if (r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CU_SUCCESS or stream == null) return error.CudaUnavailable;
        errdefer _ = r.cuStreamDestroy(stream.?);

        var cb_handle: ?cublasHandle_t = null;
        if (r.cublas) |cb| {
            var h: ?cublasHandle_t = null;
            if (cb.create(&h) == CUBLAS_STATUS_SUCCESS and h != null) {
                if (cb.setStream(h.?, stream.?) == CUBLAS_STATUS_SUCCESS) {
                    cb_handle = h.?;
                } else {
                    _ = cb.destroy(h.?);
                }
            }
        }
        errdefer if (cb_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        };

        const enc_state = std.heap.page_allocator.create(EncoderState) catch return error.BufferAllocFailed;
        enc_state.* = .{};
        errdefer std.heap.page_allocator.destroy(enc_state);

        var self: Device = .{
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .module = module.?,
            .stream = stream.?,
            .cublas_handle = cb_handle,
            .enc_state = enc_state,
            .p_linear = try buildPipeline(r, module.?, "linear_f32", .linear),
            .p_linear_gelu = try buildPipeline(r, module.?, "linear_gelu_f32", .linear_gelu),
            .p_linear_relu = try buildPipeline(r, module.?, "linear_relu_f32", .linear_relu),
            .p_linear_res_add = try buildPipeline(r, module.?, "linear_res_add_f32", .linear_res_add),
            .p_layernorm = try buildPipeline(r, module.?, "layernorm_f32", .generic),
            .p_residual_layernorm = try buildPipeline(r, module.?, "residual_layernorm_f32", .generic),
            .p_sum_pool_scale_rn = try buildPipeline(r, module.?, "sum_pool_scale_rn_f32", .generic),
            .p_masked_sum_pool_scale_rn = try buildPipeline(r, module.?, "masked_sum_pool_scale_rn_f32", .generic),
            .p_gather_cat_enc = try buildPipeline(r, module.?, "gather_cat_enc_f32", .generic),
            .p_gather_cat_dec_masked = try buildPipeline(r, module.?, "gather_cat_dec_masked_f32", .generic),
            .p_cat_dec_j = try buildPipeline(r, module.?, "cat_dec_j_f32", .generic),
            .p_cat_ctx = try buildPipeline(r, module.?, "cat_ctx_f32", .generic),
            .p_mha_self = try buildPipeline(r, module.?, "mha_self_f32", .generic),
            .p_mha_cross = try buildPipeline(r, module.?, "mha_cross_f32", .generic),
            .p_softmax_rows = try buildPipeline(r, module.?, "softmax_rows_f32", .generic),
            .p_log_softmax_rows = try buildPipeline(r, module.?, "log_softmax_rows_f32", .generic),
            .p_add_inplace = try buildPipeline(r, module.?, "add_inplace_f32", .generic),
            .p_linear_nobias = try buildPipeline(r, module.?, "linear_nobias_f32", .linear_nobias),
            .p_silu_gate_dummy = try buildPipeline(r, module.?, "gvp_ln_vector_f32", .generic),
            .p_gemm_sg = try buildPipeline(r, module.?, "gemm_nt_sg_f32", .gemm_sg),
            .p_gemm_epilogue = try buildPipeline(r, module.?, "gemm_epilogue_f32", .generic),
            .p_swiglu = try buildPipeline(r, module.?, "swiglu_f32", .generic),
            .p_adaln = try buildPipeline(r, module.?, "adaln_f32", .generic),
            .p_mul_sigmoid_add = try buildPipeline(r, module.?, "mul_sigmoid_add_f32", .generic),
            .p_mul_sigmoid = try buildPipeline(r, module.?, "mul_sigmoid_f32", .generic),
            .p_pair_bias_mha = try buildPipeline(r, module.?, "pair_bias_mha_f32", .generic),
            .p_extract_qk = try buildPipeline(r, module.?, "extract_qk_f32", .generic),
            .p_gvp_pack_s_cat = try buildPipeline(r, module.?, "gvp_pack_s_cat_f32", .generic),
            .p_gvp_gate_vout = try buildPipeline(r, module.?, "gvp_gate_vout_f32", .generic),
            .p_gvp_transpose_v = try buildPipeline(r, module.?, "gvp_transpose_v_f32", .generic),
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const cublas_tag: []const u8 = if (cb_handle != null) "+cuBLAS" else "";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d}{s})", .{ gpu_name, cc_major, cc_minor, cublas_tag }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        if (self.cublas_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        }
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuModuleUnload(self.module);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
        std.heap.page_allocator.destroy(self.enc_state);
        self.* = undefined;
    }

    fn buildPipeline(r: *const Runtime, module: CUmodule, fn_name: [:0]const u8, kind: PipelineKind) Error!Pipeline {
        var func: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&func, module, fn_name.ptr);
        if (res != CU_SUCCESS or func == null) {
            std.debug.print("CUDA kernel '{s}' not found: {s}\n", .{ fn_name, cuErrText(res) });
            return error.PipelineFailed;
        }
        var max_t: c_int = 1024;
        _ = r.cuFuncGetAttribute(&max_t, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func.?);
        return .{ .func = func.?, .max_threads = @intCast(@max(max_t, 1)), .kind = kind };
    }

    pub fn allocBuffer(self: *const Device, byte_len: usize) Error!Buffer {
        if (comptime !enabled) return error.CudaUnavailable;
        const aligned = @max(@as(usize, 16), byte_len);
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, aligned);
        if (res != CU_SUCCESS) return error.BufferAllocFailed;
        return .{ .ptr = ptr, .len = aligned, .stream = self.stream, .host = null };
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
        if (comptime !enabled) return error.CudaUnavailable;
        self.enc_state.pipe = null;
        self.enc_state.failed = false;
        return .{ .dev = self, .st = self.enc_state };
    }

    fn compilePtx(r: *const Runtime, source: [:0]const u8, cc_major: c_int, cc_minor: c_int) Error![:0]u8 {
        const gpa = std.heap.page_allocator;
        var nvrtc_maj: c_int = 0;
        var nvrtc_min: c_int = 0;
        if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);
        var cache_dir_buf: [512]u8 = undefined;
        var cache_path_buf: [640]u8 = undefined;
        var cache_dir: ?[:0]const u8 = null;
        var cache_path: ?[:0]const u8 = null;
        if (comptime builtin.link_libc) {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(source);
            hasher.update(std.mem.asBytes(&cc_major));
            hasher.update(std.mem.asBytes(&cc_minor));
            hasher.update(std.mem.asBytes(&nvrtc_maj));
            hasher.update(std.mem.asBytes(&nvrtc_min));
            const h = hasher.final();
            const dir_slice: ?[]const u8 = blk: {
                if (std.c.getenv("XDG_CACHE_HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zdesign\x00", .{s}) catch null;
                }
                if (std.c.getenv("HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zdesign\x00", .{s}) catch null;
                }
                break :blk null;
            };
            if (dir_slice) |ds| {
                cache_dir = ds[0 .. ds.len - 1 :0];
                if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
                    cache_path = ps[0 .. ps.len - 1 :0];
                    if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
                } else |_| {}
            }
        }
        var arch_buf: [48]u8 = @splat(0);
        const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
        const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
        const attempts = [_][1][*:0]const u8{
            .{arch_flag},
            .{"--gpu-architecture=compute_80"},
        };
        for (attempts, 0..) |flags, idx| {
            var prog: ?nvrtcProgram = null;
            const cr = r.nvrtcCreateProgram(&prog, source.ptr, "zdesign.cu", 0, null, null);
            if (cr != NVRTC_SUCCESS or prog == null) return error.ShaderCompileFailed;
            defer _ = r.nvrtcDestroyProgram(&prog);
            var flag_ptrs = [_][*:0]const u8{flags[0]};
            const comp = r.nvrtcCompileProgram(prog.?, 1, &flag_ptrs);
            if (comp != NVRTC_SUCCESS) {
                if (idx == 0 and comp == 5) continue; // NVRTC_ERROR_INVALID_OPTION
                var log_sz: usize = 0;
                _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
                if (log_sz > 0) {
                    if (gpa.alloc(u8, log_sz)) |log_buf| {
                        defer gpa.free(log_buf);
                        _ = r.nvrtcGetProgramLog(prog.?, log_buf.ptr);
                        std.debug.print("CUDA NVRTC compile error:\n{s}\n", .{std.mem.sliceTo(log_buf, 0)});
                    } else |_| {}
                }
                return error.ShaderCompileFailed;
            }
            var ptx_sz: usize = 0;
            if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) return error.ShaderCompileFailed;
            const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.BufferAllocFailed;
            errdefer gpa.free(ptx);
            if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) return error.ShaderCompileFailed;
            if (comptime builtin.link_libc) {
                if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
            }
            return ptx;
        }
        unreachable;
    }

    fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
        if (comptime !enabled) return null;
        const S = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
            extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
            extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = S.open(path.ptr, 0);
        if (fd < 0) return null;
        defer _ = S.close(fd);
        const end = S.lseek(fd, 0, 2);
        if (end <= 0 or end > 64 * 1024 * 1024) return null;
        if (S.lseek(fd, 0, 0) != 0) return null;
        const sz: usize = @intCast(end);
        const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
        var off: usize = 0;
        while (off < sz) {
            const n = S.read(fd, buf.ptr + off, sz - off);
            if (n <= 0) {
                gpa.free(buf);
                return null;
            }
            off += @intCast(n);
        }
        return buf;
    }

    fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
        if (comptime !enabled) return;
        const S = struct {
            extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
            extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
            extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
            extern "c" fn unlink(p: [*:0]const u8) c_int;
            extern "c" fn getpid() c_int;
        };
        var parent_buf: [512]u8 = undefined;
        if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
            if (slash < parent_buf.len) {
                @memcpy(parent_buf[0..slash], dir[0..slash]);
                parent_buf[slash] = 0;
                _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
            }
        };
        _ = S.mkdir(dir.ptr, 0o755);
        var tmp_buf: [700]u8 = undefined;
        const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
        const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
        const fd = S.open(tmp_z.ptr, 577, 0o644);
        if (fd < 0) return;
        var off: usize = 0;
        var ok = true;
        while (off < ptx.len) {
            const n = S.write(fd, ptx.ptr + off, ptx.len - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += @intCast(n);
        }
        _ = S.close(fd);
        if (ok) {
            if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
        } else {
            _ = S.unlink(tmp_z.ptr);
        }
    }
};

test "CUDA shaders compile and match CPU reference" {
    if (comptime !enabled) return error.SkipZigTest;
    var dev = Device.open() catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer dev.deinit();

    const compute = @import("compute.zig");
    const M: usize = 32;
    const N: usize = 64;
    const K: usize = 48;

    const alloc = std.testing.allocator;
    const X = try alloc.alloc(f32, M * K);
    defer alloc.free(X);
    const W = try alloc.alloc(f32, N * K);
    defer alloc.free(W);
    const B = try alloc.alloc(f32, N);
    defer alloc.free(B);
    const Y_cpu = try alloc.alloc(f32, M * N);
    defer alloc.free(Y_cpu);
    const Y_gpu = try alloc.alloc(f32, M * N);
    defer alloc.free(Y_gpu);

    var rng = compute.Rng.init(42);
    for (X) |*v| v.* = rng.nextF32() * 2.0 - 1.0;
    for (W) |*v| v.* = rng.nextF32() * 2.0 - 1.0;
    for (B) |*v| v.* = rng.nextF32() * 0.5 - 0.25;

    // 1. linear_gelu parity (exercises cuBLAS + gemm_epilogue)
    compute.linearGelu(X, W, B, Y_cpu, M, N, K);

    var bx = try dev.uploadF32(X);
    defer bx.deinit();
    var bw = try dev.uploadF32(W);
    defer bw.deinit();
    var bb = try dev.uploadF32(B);
    defer bb.deinit();
    var by = try dev.allocBuffer(M * N * 4);
    defer by.deinit();

    const lp: LinearParams = .{ .M = M, .N = N, .K = K };
    var enc = try dev.beginCompute();
    enc.setPipeline(dev.p_linear_gelu);
    enc.setBuffer(0, bx, 0);
    enc.setBuffer(1, bw, 0);
    enc.setBuffer(2, bb, 0);
    enc.setBuffer(3, by, 0);
    enc.setBytes(4, &lp, @sizeOf(LinearParams));
    enc.dispatch(.{ .width = N, .height = M, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
    try enc.finish();

    by.readSlice(f32, Y_gpu);
    var max_err: f32 = 0.0;
    for (Y_cpu, Y_gpu) |c, g| {
        max_err = @max(max_err, @abs(c - g));
    }
    try std.testing.expect(max_err < 1e-4);

    // 2. gemm_nt_sg_f32 parity (with ReLU)
    compute.linearRelu(X, W, B, Y_cpu, M, N, K);
    const gp: GemmParams = .{ .M = M, .N = N, .K = K, .flags = 1 | (1 << 2) };
    var enc2 = try dev.beginCompute();
    enc2.setPipeline(dev.p_gemm_sg);
    enc2.setBuffer(0, bx, 0);
    enc2.setBuffer(1, bw, 0);
    enc2.setBuffer(2, bb, 0);
    enc2.setBuffer(3, by, 0);
    enc2.setBytes(4, &gp, @sizeOf(GemmParams));
    enc2.dispatchGroups(.{ .width = (N + 31) / 32, .height = (M + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    try enc2.finish();
    by.readSlice(f32, Y_gpu);
    max_err = 0.0;
    for (Y_cpu, Y_gpu) |c, g| {
        max_err = @max(max_err, @abs(c - g));
    }
    try std.testing.expect(max_err < 1e-4);

    // 3. LayerNorm parity
    const G = try alloc.alloc(f32, N);
    defer alloc.free(G);
    for (G) |*v| v.* = 0.5 + rng.nextF32();
    const LN_cpu = try alloc.alloc(f32, M * N);
    defer alloc.free(LN_cpu);
    const LN_gpu = try alloc.alloc(f32, M * N);
    defer alloc.free(LN_gpu);
    compute.layerNorm(Y_cpu, G, B, LN_cpu, M, N, 1e-5);

    var bg = try dev.uploadF32(G);
    defer bg.deinit();
    var bln = try dev.allocBuffer(M * N * 4);
    defer bln.deinit();
    const LNParams = extern struct { rows: u32, cols: u32, eps: f32 };
    const lnp: LNParams = .{ .rows = M, .cols = N, .eps = 1e-5 };
    var enc3 = try dev.beginCompute();
    enc3.setPipeline(dev.p_layernorm);
    enc3.setBuffer(0, by, 0);
    enc3.setBuffer(1, bg, 0);
    enc3.setBuffer(2, bb, 0);
    enc3.setBuffer(3, bln, 0);
    enc3.setBytes(4, &lnp, @sizeOf(LNParams));
    enc3.dispatchGroups(.{ .width = M, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    try enc3.finish();
    bln.readSlice(f32, LN_gpu);
    max_err = 0.0;
    for (LN_cpu, LN_gpu) |c, g| {
        max_err = @max(max_err, @abs(c - g));
    }
    try std.testing.expect(max_err < 1e-4);

    // 4. log_softmax_rows parity
    const LS_cpu = try alloc.alloc(f32, M * N);
    defer alloc.free(LS_cpu);
    const LS_gpu = try alloc.alloc(f32, M * N);
    defer alloc.free(LS_gpu);
    compute.logSoftmaxRows(LN_cpu, LS_cpu, M, N);
    const sh = [2]u32{ M, N };
    var enc4 = try dev.beginCompute();
    enc4.setPipeline(dev.p_log_softmax_rows);
    enc4.setBuffer(0, bln, 0);
    enc4.setBuffer(1, by, 0);
    enc4.setBytes(2, &sh, 8);
    enc4.dispatch(.{ .width = M, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    try enc4.finish();
    by.readSlice(f32, LS_gpu);
    max_err = 0.0;
    for (LS_cpu, LS_gpu) |c, g| {
        max_err = @max(max_err, @abs(c - g));
    }
    try std.testing.expect(max_err < 1e-4);

    // 5. Fallback gemm_nt_sg_f32 (without cuBLAS) parity
    {
        const saved_cb = dev.cublas_handle;
        dev.cublas_handle = null;
        defer dev.cublas_handle = saved_cb;
        compute.linearGelu(X, W, B, Y_cpu, M, N, K);
        const gp_gelu: GemmParams = .{ .M = M, .N = N, .K = K, .flags = 1 | (2 << 2) };
        var enc5 = try dev.beginCompute();
        enc5.setPipeline(dev.p_gemm_sg);
        enc5.setBuffer(0, bx, 0);
        enc5.setBuffer(1, bw, 0);
        enc5.setBuffer(2, bb, 0);
        enc5.setBuffer(3, by, 0);
        enc5.setBytes(4, &gp_gelu, @sizeOf(GemmParams));
        enc5.dispatchGroups(.{ .width = (N + 31) / 32, .height = (M + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try enc5.finish();
        by.readSlice(f32, Y_gpu);
        max_err = 0.0;
        for (Y_cpu, Y_gpu) |c, g| {
            max_err = @max(max_err, @abs(c - g));
        }
        try std.testing.expect(max_err < 1e-4);
    }

    // 6. Residual LayerNorm + SwiGLU + AdaLN parity
    {
        const A_host = try alloc.alloc(f32, M * N);
        defer alloc.free(A_host);
        for (A_host) |*v| v.* = rng.nextF32() * 2.0 - 1.0;
        var ba = try dev.uploadF32(A_host);
        defer ba.deinit();

        const sum_host = try alloc.alloc(f32, M * N);
        defer alloc.free(sum_host);
        for (0..M * N) |i| sum_host[i] = A_host[i] + Y_cpu[i];
        compute.layerNorm(sum_host, G, B, LN_cpu, M, N, 1e-5);

        const LNParams2 = extern struct { rows: u32, cols: u32, eps: f32 };
        const lnp2: LNParams2 = .{ .rows = M, .cols = N, .eps = 1e-5 };
        var enc6 = try dev.beginCompute();
        enc6.setPipeline(dev.p_residual_layernorm);
        enc6.setBuffer(0, ba, 0);
        enc6.setBuffer(1, by, 0);
        enc6.setBuffer(2, bg, 0);
        enc6.setBuffer(3, bb, 0);
        enc6.setBuffer(4, bln, 0);
        enc6.setBytes(5, &lnp2, @sizeOf(LNParams2));
        enc6.dispatchGroups(.{ .width = M, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try enc6.finish();
        bln.readSlice(f32, LN_gpu);
        max_err = 0.0;
        for (LN_cpu, LN_gpu) |c, g| {
            max_err = @max(max_err, @abs(c - g));
        }
        try std.testing.expect(max_err < 1e-4);

        // SwiGLU: X[M, 2*D] -> Y[M, D] where D = N/2
        const D = N / 2;
        const sw_cpu = try alloc.alloc(f32, M * D);
        defer alloc.free(sw_cpu);
        const sw_gpu = try alloc.alloc(f32, M * D);
        defer alloc.free(sw_gpu);
        for (0..M) |r| {
            for (0..D) |c| {
                const val = A_host[r * (2 * D) + c];
                const gate = A_host[r * (2 * D) + D + c];
                sw_cpu[r * D + c] = (gate / (1.0 + @exp(-gate))) * val;
            }
        }
        var bsw = try dev.allocBuffer(M * D * 4);
        defer bsw.deinit();
        const sw_sh = [2]u32{ M, D };
        var enc7 = try dev.beginCompute();
        enc7.setPipeline(dev.p_swiglu);
        enc7.setBuffer(0, ba, 0);
        enc7.setBuffer(1, bsw, 0);
        enc7.setBytes(2, &sw_sh, 8);
        enc7.dispatch(.{ .width = D, .height = M, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
        try enc7.finish();
        bsw.readSlice(f32, sw_gpu);
        max_err = 0.0;
        for (sw_cpu, sw_gpu) |c, g| {
            max_err = @max(max_err, @abs(c - g));
        }
        try std.testing.expect(max_err < 1e-5);
    }
}
