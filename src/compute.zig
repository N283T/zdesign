//! Pure-Zig CPU compute ops with NEON/SIMD vectorization and optional macOS
//! Accelerate `cblas_sgemm` (AMX) via dynamic `dlopen`.

const std = @import("std");
const builtin = @import("builtin");

const Vec8 = @Vector(8, f32);
const Vec4 = @Vector(4, f32);

const CblasSgemmFn = *const fn (
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) callconv(.c) void;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

var accel_sgemm: ?CblasSgemmFn = null;
var accel_once: std.atomic.Value(u8) = .init(0);

fn getAccelerateSgemm() ?CblasSgemmFn {
    if (comptime builtin.os.tag != .macos) return null;
    switch (accel_once.load(.acquire)) {
        1 => return null,
        2 => return accel_sgemm,
        else => {},
    }
    const handle = std.c.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", .{ .LAZY = true });
    const sym = if (handle) |h| std.c.dlsym(h, "cblas_sgemm") else null;
    if (sym) |s| {
        accel_sgemm = @ptrCast(@alignCast(s));
        accel_once.store(2, .release);
        return accel_sgemm;
    }
    accel_once.store(1, .release);
    return null;
}

/// Exact-ish `erf(x)` (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
pub inline fn erf(x: f32) f32 {
    const s: f32 = if (x < 0.0) -1.0 else 1.0;
    const a: f32 = @abs(x);
    const t: f32 = 1.0 / (1.0 + 0.3275911 * a);
    const poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
    return s * (1.0 - poly * @exp(-a * a));
}

pub inline fn gelu(x: f32) f32 {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn relu(x: f32) f32 {
    return if (x > 0.0) x else 0.0;
}

pub inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    const n = a.len;
    var acc0: Vec8 = @splat(0.0);
    var acc1: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a0: Vec8 = a[i..][0..8].*;
        const b0: Vec8 = b[i..][0..8].*;
        const a1: Vec8 = a[i + 8 ..][0..8].*;
        const b1: Vec8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec8, a0, b0, acc0);
        acc1 = @mulAdd(Vec8, a1, b1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i + 4 <= n) : (i += 4) {
        const a4: Vec4 = a[i..][0..4].*;
        const b4: Vec4 = b[i..][0..4].*;
        sum += @reduce(.Add, a4 * b4);
    }
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// `Y[M, N] = X[M, K] @ W[N, K]^T (+ b[N])` (or `+=` when `accum == true`).
pub fn linear(
    X: []const f32,
    W: []const f32,
    bias: ?[]const f32,
    Y: []f32,
    M: usize,
    N: usize,
    K: usize,
    accum: bool,
) void {
    if (M == 0 or N == 0) return;
    if (M >= 4 and K >= 16 and N >= 16) {
        if (getAccelerateSgemm()) |sgemm| {
            sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                @intCast(M),
                @intCast(N),
                @intCast(K),
                1.0,
                X.ptr,
                @intCast(K),
                W.ptr,
                @intCast(K),
                if (accum) 1.0 else 0.0,
                Y.ptr,
                @intCast(N),
            );
            if (bias) |b| {
                for (0..M) |r| {
                    const yr = Y[r * N .. (r + 1) * N];
                    var c: usize = 0;
                    while (c + 8 <= N) : (c += 8) {
                        const yv: Vec8 = yr[c..][0..8].*;
                        const bv: Vec8 = b[c..][0..8].*;
                        yr[c..][0..8].* = yv + bv;
                    }
                    while (c < N) : (c += 1) yr[c] += b[c];
                }
            }
            return;
        }
    }
    for (0..M) |r| {
        const xr = X[r * K .. (r + 1) * K];
        const yr = Y[r * N .. (r + 1) * N];
        for (0..N) |c| {
            const wr = W[c * K .. (c + 1) * K];
            var v = dotSimd(xr, wr);
            if (bias) |b| v += b[c];
            if (accum) yr[c] += v else yr[c] = v;
        }
    }
}

pub fn linearGelu(X: []const f32, W: []const f32, bias: ?[]const f32, Y: []f32, M: usize, N: usize, K: usize) void {
    linear(X, W, bias, Y, M, N, K, false);
    for (Y[0 .. M * N]) |*v| v.* = gelu(v.*);
}

pub fn linearRelu(X: []const f32, W: []const f32, bias: ?[]const f32, Y: []f32, M: usize, N: usize, K: usize) void {
    linear(X, W, bias, Y, M, N, K, false);
    for (Y[0 .. M * N]) |*v| v.* = relu(v.*);
}

/// `Y[r, :] = LayerNorm(X[r, :]) * gamma + beta` (in-place allowed when `X.ptr == Y.ptr`).
pub fn layerNorm(X: []const f32, gamma: []const f32, beta: []const f32, Y: []f32, rows: usize, cols: usize, eps: f32) void {
    const inv_c = 1.0 / @as(f32, @floatFromInt(cols));
    for (0..rows) |r| {
        const xr = X[r * cols .. (r + 1) * cols];
        const yr = Y[r * cols .. (r + 1) * cols];
        var sum: f32 = 0.0;
        for (xr) |v| sum += v;
        const mean = sum * inv_c;
        var vsum: f32 = 0.0;
        for (xr) |v| {
            const d = v - mean;
            vsum += d * d;
        }
        const inv_std = 1.0 / @sqrt(vsum * inv_c + eps);
        for (0..cols) |c| {
            yr[c] = (xr[c] - mean) * inv_std * gamma[c] + beta[c];
        }
    }
}

/// ESM-IF1 `Normalize` (uses unbiased sample variance `var(dim, unbiased=True)` + `sqrt(var + eps) + eps`!).
pub fn esmNormalize(X: []const f32, gain: []const f32, bias: []const f32, Y: []f32, rows: usize, cols: usize, eps: f32) void {
    const inv_c = 1.0 / @as(f32, @floatFromInt(cols));
    const inv_c_unbiased = if (cols > 1) 1.0 / @as(f32, @floatFromInt(cols - 1)) else 1.0;
    for (0..rows) |r| {
        const xr = X[r * cols .. (r + 1) * cols];
        const yr = Y[r * cols .. (r + 1) * cols];
        var sum: f32 = 0.0;
        for (xr) |v| sum += v;
        const mean = sum * inv_c;
        var vsum: f32 = 0.0;
        for (xr) |v| {
            const d = v - mean;
            vsum += d * d;
        }
        const sigma = @sqrt(vsum * inv_c_unbiased + eps);
        const inv_s = 1.0 / (sigma + eps);
        for (0..cols) |c| {
            yr[c] = gain[c] * (xr[c] - mean) * inv_s + bias[c];
        }
    }
}

pub fn logSoftmaxRows(X: []const f32, Y: []f32, rows: usize, cols: usize) void {
    for (0..rows) |r| {
        const xr = X[r * cols .. (r + 1) * cols];
        const yr = Y[r * cols .. (r + 1) * cols];
        var m: f32 = -std.math.inf(f32);
        for (xr) |v| {
            if (v > m) m = v;
        }
        var sum: f32 = 0.0;
        for (xr) |v| sum += @exp(v - m);
        const lse = m + @log(sum);
        for (0..cols) |c| yr[c] = xr[c] - lse;
    }
}

pub fn softmaxRow(logits: []const f32, probs: []f32) void {
    var m: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > m) m = v;
    }
    var sum: f32 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(v - m);
        probs[i] = e;
        sum += e;
    }
    const inv = 1.0 / sum;
    for (probs) |*p| p.* *= inv;
}

pub inline fn vec3Sub(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

pub inline fn vec3Add(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}

pub inline fn vec3Cross(a: [3]f32, b: [3]f32) [3]f32 {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

pub inline fn vec3Dot(a: [3]f32, b: [3]f32) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

pub inline fn vec3DistEps(a: [3]f32, b: [3]f32, eps: f32) f32 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz + eps);
}

/// Virtual CB atom position matching ProteinMPNN / LigandMPNN exactly.
pub inline fn virtualCb(n: [3]f32, ca: [3]f32, c: [3]f32) [3]f32 {
    const b = vec3Sub(ca, n);
    const cv = vec3Sub(c, ca);
    const a = vec3Cross(b, cv);
    return .{
        -0.58273431 * a[0] + 0.56802827 * b[0] - 0.54067466 * cv[0] + ca[0],
        -0.58273431 * a[1] + 0.56802827 * b[1] - 0.54067466 * cv[1] + ca[1],
        -0.58273431 * a[2] + 0.56802827 * b[2] - 0.54067466 * cv[2] + ca[2],
    };
}

pub inline fn rbf16(d: f32, d_min: f32, d_max: f32, out: *[16]f32) void {
    const d_sigma = (d_max - d_min) / 16.0;
    const step = (d_max - d_min) / 15.0;
    inline for (0..16) |i| {
        const mu = d_min + step * @as(f32, @floatFromInt(i));
        const z = (d - mu) / d_sigma;
        out[i] = @exp(-(z * z));
    }
}

/// Simple deterministic Philox/SplitMix64-based PRNG returning uniform [0, 1).
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = seed +% 0x9E3779B97F4A7C15 };
    }

    pub fn nextU64(self: *Rng) u64 {
        var z = self.state;
        self.state +%= 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    pub fn nextF32(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) * (1.0 / 16777216.0);
    }

    pub fn sampleCategorical(self: *Rng, probs: []const f32) usize {
        const u = self.nextF32();
        var cdf: f32 = 0.0;
        for (probs, 0..) |p, i| {
            cdf += p;
            if (u < cdf) return i;
        }
        return probs.len - 1;
    }
};

test "erf and gelu accuracy" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), gelu(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), gelu(1.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.1586553), gelu(-1.0), 1e-5);
}
