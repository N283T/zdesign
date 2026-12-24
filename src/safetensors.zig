//! Zero-copy mmap SafeTensors reader (single-file F32/BF16/F16/I32/I64).

const std = @import("std");
const posix = std.posix;
const Allocator = std.mem.Allocator;

pub const DType = enum {
    f32,
    bf16,
    f16,
    i32,
    i64,

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        return null;
    }
};

pub const TensorInfo = struct {
    dtype: DType,
    ndim: u8,
    shape: [6]usize,
    offset: usize,
    len: usize,

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

pub const Store = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    data: []align(std.heap.page_size_min) const u8,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    metadata: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn open(allocator: Allocator, path: []const u8) !Store {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size < 8) return error.InvalidSafetensors;
        const size: usize = @intCast(stat.size);
        const mapped = try posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer posix.munmap(mapped);

        const header_len = std.mem.readInt(u64, mapped[0..8], .little);
        if (header_len == 0 or header_len > 128 * 1024 * 1024 or 8 + header_len > mapped.len) {
            return error.InvalidSafetensors;
        }
        const data_base: usize = @intCast(8 + header_len);
        const header_json = mapped[8..data_base];

        var store: Store = .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .data = mapped,
        };
        errdefer {
            store.tensors.deinit(allocator);
            store.metadata.deinit(allocator);
            store.arena.deinit();
        }

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) {
                if (kv.value_ptr.* == .object) {
                    var mit = kv.value_ptr.object.iterator();
                    while (mit.next()) |mkv| {
                        if (mkv.value_ptr.* == .string) {
                            const kcopy = try store.arena.allocator().dupe(u8, mkv.key_ptr.*);
                            const vcopy = try store.arena.allocator().dupe(u8, mkv.value_ptr.string);
                            try store.metadata.put(allocator, kcopy, vcopy);
                        }
                    }
                }
                continue;
            }
            if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
            const meta = kv.value_ptr.object;
            const dtype_v = meta.get("dtype") orelse return error.InvalidSafetensors;
            if (dtype_v != .string) return error.InvalidSafetensors;
            const dtype = DType.parse(dtype_v.string) orelse return error.UnsupportedDType;

            const shape_v = meta.get("shape") orelse return error.InvalidSafetensors;
            if (shape_v != .array or shape_v.array.items.len > 6) return error.InvalidSafetensors;
            var shape: [6]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (shape_v.array.items, 0..) |d, i| {
                if (d != .integer or d.integer < 0) return error.InvalidSafetensors;
                shape[i] = @intCast(d.integer);
            }

            const off_v = meta.get("data_offsets") orelse return error.InvalidSafetensors;
            if (off_v != .array or off_v.array.items.len != 2) return error.InvalidSafetensors;
            if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.InvalidSafetensors;
            const s_off: usize = @intCast(off_v.array.items[0].integer);
            const e_off: usize = @intCast(off_v.array.items[1].integer);
            if (e_off < s_off or e_off > mapped.len - data_base) return error.InvalidSafetensors;

            const key_copy = try store.arena.allocator().dupe(u8, name);
            try store.tensors.put(allocator, key_copy, .{
                .dtype = dtype,
                .ndim = @intCast(shape_v.array.items.len),
                .shape = shape,
                .offset = data_base + s_off,
                .len = e_off - s_off,
            });
        }
        return store;
    }

    pub fn deinit(self: *Store) void {
        self.tensors.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        self.arena.deinit();
        posix.munmap(self.data);
        self.* = undefined;
    }

    pub fn get(self: *const Store, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn getMetaInt(self: *const Store, key: []const u8, default: usize) usize {
        const s = self.metadata.get(key) orelse return default;
        return std.fmt.parseInt(usize, s, 10) catch default;
    }

    pub fn getMetaFloat(self: *const Store, key: []const u8, default: f32) f32 {
        const s = self.metadata.get(key) orelse return default;
        return std.fmt.parseFloat(f32, s) catch default;
    }

    /// Borrow FP32 tensor slice directly from mmap (zero-copy when aligned & F32).
    pub fn sliceF32(self: *const Store, name: []const u8) ![]const f32 {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        if (info.dtype != .f32) return error.UnsupportedDType;
        const raw = self.data[info.offset .. info.offset + info.len];
        const ptr: [*]const f32 = @ptrCast(@alignCast(raw.ptr));
        return ptr[0 .. info.len / 4];
    }

    /// Allocate and copy a tensor into a contiguous `[]f32`.
    pub fn allocF32(self: *const Store, allocator: Allocator, name: []const u8) ![]f32 {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const n = info.numel();
        const dst = try allocator.alloc(f32, n);
        errdefer allocator.free(dst);
        const raw = self.data[info.offset .. info.offset + info.len];
        switch (info.dtype) {
            .f32 => @memcpy(std.mem.sliceAsBytes(dst), raw),
            .bf16 => {
                for (0..n) |i| {
                    const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
                    dst[i] = @bitCast(bits);
                }
            },
            .f16 => {
                for (0..n) |i| {
                    const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                    dst[i] = @floatCast(h);
                }
            },
            else => return error.UnsupportedDType,
        }
        return dst;
    }

    /// Load a tensor optionally (returns null if missing).
    pub fn allocF32Optional(self: *const Store, allocator: Allocator, name: []const u8) !?[]f32 {
        if (self.tensors.get(name) == null) return null;
        return try self.allocF32(allocator, name);
    }
};

test "safetensors parse minimal f32" {
    const alloc = std.testing.allocator;
    const header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    var buf: [8 + header.len + 8]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], header.len, .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    const vals = [2]f32{ 1.5, -2.25 };
    @memcpy(buf[8 + header.len ..], std.mem.asBytes(&vals));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "t.safetensors", .data = &buf });
    const full = try tmp.dir.realPathFileAlloc(io, "t.safetensors", alloc);
    defer alloc.free(full);

    var store = try Store.open(alloc, full);
    defer store.deinit();
    const w = try store.allocF32(alloc, "w");
    defer alloc.free(w);
    try std.testing.expectEqual(@as(usize, 2), w.len);
    try std.testing.expectEqual(@as(f32, 1.5), w[0]);
    try std.testing.expectEqual(@as(f32, -2.25), w[1]);
}
