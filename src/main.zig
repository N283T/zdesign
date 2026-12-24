//! `zdesign` CLI — pure-Zig protein design suite with Apple Metal GPU acceleration.

const std = @import("std");
const zdesign = @import("zdesign");

const ModelKind = enum {
    proteinmpnn,
    solublempnn,
    ligandmpnn,
    esm_if1,
};

const Command = enum {
    design,
    score,
};

const Args = struct {
    cmd: Command,
    model: ModelKind = .proteinmpnn,
    input: []const u8 = "",
    weights: []const u8 = "",
    chains: []const u8 = "",
    ligand: []const u8 = "",
    ligand_sdf: []const u8 = "",
    fixed_positions: []const u8 = "",
    num_seqs: usize = 4,
    temp: f32 = 0.1,
    seed: u64 = 37,
    use_gpu: bool = false,
    backbone_only: bool = false,
    no_atom_context: bool = false,
    json: bool = false,
    dump_logprobs: []const u8 = "",
};

fn usage() void {
    std.debug.print(
        \\Usage: zdesign <design|score> --model <proteinmpnn|solublempnn|ligandmpnn|esm_if1> --input <struct.pdb|cif> [options]
        \\
        \\Options:
        \\  --model <name>            Model architecture (default: proteinmpnn)
        \\  --weights <path>          Path to .safetensors weights (auto-resolved in ~/.cache/zdesign/weights/)
        \\  --input <path>            Input .pdb or .cif structure
        \\  --chains <list>           Filter chains (e.g. A or A,B)
        \\  --ligand <resname>        Filter hetero ligand resname(s) for LigandMPNN (e.g. SRL)
        \\  --ligand-sdf <path>       Append ligand heavy atoms from a V2000 .sdf file
        \\  --fixed-positions <spec>  Fixed residues (e.g. A10,A12-15)
        \\  --num-seqs <N>            Number of sequences to design (default: 4)
        \\  --temp <T>                Sampling temperature (default: 0.1)
        \\  --seed <S>                RNG seed (default: 37)
        \\  --backbone-only           Unconditional scoring (ignore sequence context)
        \\  --no-atom-context         Disable hetero atom context in LigandMPNN
        \\  --cpu | --gpu             Select CPU (NEON/Accelerate) or Apple Metal GPU backend
        \\  --dump-logprobs <path>    Write raw FP32 log_probs [L, V] to binary file
        \\  --json                    Print JSON output
        \\
    , .{});
}

fn defaultWeightsPath(allocator: std.mem.Allocator, model: ModelKind) ![]u8 {
    const home = std.c.getenv("HOME") orelse return error.MissingHome;
    const home_s = std.mem.span(home);
    const fname = switch (model) {
        .proteinmpnn => "proteinmpnn_v_48_020.safetensors",
        .solublempnn => "solublempnn_v_48_020.safetensors",
        .ligandmpnn => "ligandmpnn_v_32_010_25.safetensors",
        .esm_if1 => "esm_if1_gvp4_t16_142M_UR50.safetensors",
    };
    return std.fmt.allocPrint(allocator, "{s}/.cache/zdesign/weights/{s}", .{ home_s, fname });
}

fn parseArgs(allocator: std.mem.Allocator, args_slice: []const []const u8) !Args {
    if (args_slice.len < 2) {
        usage();
        return error.InvalidArgs;
    }
    const cmd_str = args_slice[1];
    const cmd: Command = if (std.mem.eql(u8, cmd_str, "design"))
        .design
    else if (std.mem.eql(u8, cmd_str, "score"))
        .score
    else {
        usage();
        return error.InvalidArgs;
    };
    _ = allocator;

    var a: Args = .{ .cmd = cmd };
    var i: usize = 2;
    while (i < args_slice.len) : (i += 1) {
        const flag = args_slice[i];
        if (std.mem.eql(u8, flag, "--model") and i + 1 < args_slice.len) {
            i += 1;
            const mv = args_slice[i];
            if (std.mem.eql(u8, mv, "proteinmpnn")) {
                a.model = .proteinmpnn;
            } else if (std.mem.eql(u8, mv, "solublempnn")) {
                a.model = .solublempnn;
            } else if (std.mem.eql(u8, mv, "ligandmpnn")) {
                a.model = .ligandmpnn;
            } else if (std.mem.eql(u8, mv, "esm_if1") or std.mem.eql(u8, mv, "esm-if1")) {
                a.model = .esm_if1;
            } else return error.UnknownModel;
        } else if (std.mem.eql(u8, flag, "--input") and i + 1 < args_slice.len) {
            i += 1;
            a.input = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--weights") and i + 1 < args_slice.len) {
            i += 1;
            a.weights = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--chains") and i + 1 < args_slice.len) {
            i += 1;
            a.chains = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--ligand") and i + 1 < args_slice.len) {
            i += 1;
            a.ligand = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--ligand-sdf") and i + 1 < args_slice.len) {
            i += 1;
            a.ligand_sdf = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--fixed-positions") and i + 1 < args_slice.len) {
            i += 1;
            a.fixed_positions = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--num-seqs") and i + 1 < args_slice.len) {
            i += 1;
            a.num_seqs = try std.fmt.parseInt(usize, args_slice[i], 10);
        } else if (std.mem.eql(u8, flag, "--temp") and i + 1 < args_slice.len) {
            i += 1;
            a.temp = try std.fmt.parseFloat(f32, args_slice[i]);
        } else if (std.mem.eql(u8, flag, "--seed") and i + 1 < args_slice.len) {
            i += 1;
            a.seed = try std.fmt.parseInt(u64, args_slice[i], 10);
        } else if (std.mem.eql(u8, flag, "--dump-logprobs") and i + 1 < args_slice.len) {
            i += 1;
            a.dump_logprobs = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--gpu")) {
            a.use_gpu = true;
        } else if (std.mem.eql(u8, flag, "--cpu")) {
            a.use_gpu = false;
        } else if (std.mem.eql(u8, flag, "--backbone-only")) {
            a.backbone_only = true;
        } else if (std.mem.eql(u8, flag, "--no-atom-context")) {
            a.no_atom_context = true;
        } else if (std.mem.eql(u8, flag, "--json")) {
            a.json = true;
        } else if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            usage();
            std.process.exit(0);
        } else {
            std.debug.print("Unknown argument: {s}\n", .{flag});
            return error.InvalidArgs;
        }
    }
    if (a.input.len == 0) {
        std.debug.print("Error: --input is required\n", .{});
        return error.InvalidArgs;
    }
    return a;
}

fn writeFileBytes(path: []const u8, bytes: []const u8) !void {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const argv = try init.minimal.args.toSlice(allocator);
    defer allocator.free(argv);

    const args = parseArgs(allocator, argv) catch {
        std.process.exit(2);
    };

    const weights_owned: ?[]u8 = if (args.weights.len == 0) try defaultWeightsPath(allocator, args.model) else null;
    defer if (weights_owned) |w| allocator.free(w);
    const weights_path = if (weights_owned) |w| w else args.weights;

    var st = try zdesign.structure.loadFile(allocator, args.input, .{
        .chains = args.chains,
        .ligand_resname = args.ligand,
    });
    defer st.deinit();

    if (args.ligand_sdf.len > 0) {
        try zdesign.structure.appendSdfContext(allocator, &st, args.ligand_sdf, "LIG");
    }

    var gpu_dev_storage: ?zdesign.metal.Device = null;
    defer if (gpu_dev_storage) |*d| d.deinit();
    var gpu_dev: ?*const zdesign.metal.Device = null;
    if (args.use_gpu) {
        gpu_dev_storage = zdesign.metal.Device.open() catch |err| {
            std.debug.print("Warning: Metal GPU unavailable ({s}), falling back to CPU\n", .{@errorName(err)});
            return err;
        };
        gpu_dev = &gpu_dev_storage.?;
    }

    const backend_label: []const u8 = if (gpu_dev) |d| d.name() else "CPU";

    var out_buf: [64 * 1024]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(init.io, &out_buf);
    const stdout = &stdout_w.interface;

    switch (args.model) {
        .proteinmpnn, .solublempnn, .ligandmpnn => {
            var model = try zdesign.mpnn.Model.load(allocator, weights_path);
            defer model.deinit();
            if (gpu_dev) |d| try model.uploadToGpu(d);

            const t0 = nowNs();
            switch (args.cmd) {
                .score => {
                    var res = try zdesign.mpnn.score(allocator, &model, &st, args.backbone_only, !args.no_atom_context, gpu_dev);
                    defer res.deinit();
                    const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

                    if (args.dump_logprobs.len > 0) {
                        try writeFileBytes(args.dump_logprobs, std.mem.sliceAsBytes(res.log_probs));
                    }
                    const native_seq = try st.sequence(allocator);
                    defer allocator.free(native_seq);
                    if (args.json) {
                        try stdout.print(
                            "{{\"model\":\"{s}\",\"backend\":\"{s}\",\"length\":{d},\"context_atoms\":{d},\"valid_residues\":{d},\"mean_nll\":{d:.6},\"time_ms\":{d:.2},\"sequence\":\"{s}\"}}\n",
                            .{ @tagName(args.model), backend_label, res.L, st.context_atoms.len, res.valid_count, res.mean_nll, dt_ms, native_seq },
                        );
                    } else {
                        try stdout.print("model={s} backend={s} L={d} ctx_atoms={d} valid={d} mean_nll={d:.6} time_ms={d:.2}\n", .{
                            @tagName(args.model), backend_label, res.L, st.context_atoms.len, res.valid_count, res.mean_nll, dt_ms,
                        });
                    }
                },
                .design => {
                    const fixed = try zdesign.structure.parseFixedPositions(allocator, &st, args.fixed_positions);
                    defer allocator.free(fixed);
                    const designs = try zdesign.mpnn.design(
                        allocator,
                        &model,
                        &st,
                        fixed,
                        args.num_seqs,
                        args.temp,
                        args.seed,
                        !args.no_atom_context,
                        gpu_dev,
                    );
                    defer {
                        for (designs) |*d| d.deinit();
                        allocator.free(designs);
                    }
                    const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
                    if (args.json) {
                        try stdout.print("{{\"model\":\"{s}\",\"backend\":\"{s}\",\"length\":{d},\"context_atoms\":{d},\"time_ms\":{d:.2},\"designs\":[", .{
                            @tagName(args.model), backend_label, st.residues.len, st.context_atoms.len, dt_ms,
                        });
                        for (designs, 0..) |d, i| {
                            if (i > 0) try stdout.print(",", .{});
                            try stdout.print("{{\"id\":{d},\"score\":{d:.4},\"seq_recovery\":{d:.4},\"seq\":\"{s}\"}}", .{
                                i + 1, d.score, d.seq_recovery, d.seq,
                            });
                        }
                        try stdout.print("]}}\n", .{});
                    } else {
                        const native_seq = try st.sequence(allocator);
                        defer allocator.free(native_seq);
                        try stdout.print(">native model={s} backend={s} L={d} ctx_atoms={d} temp={d:.3} time_ms={d:.2}\n{s}\n", .{
                            @tagName(args.model), backend_label, st.residues.len, st.context_atoms.len, args.temp, dt_ms, native_seq,
                        });
                        for (designs, 0..) |d, i| {
                            try stdout.print(">design_{d} score={d:.4} seq_recovery={d:.4}\n{s}\n", .{
                                i + 1, d.score, d.seq_recovery, d.seq,
                            });
                        }
                    }
                },
            }
        },
        .esm_if1 => {
            var model = try zdesign.esm_if1.Model.load(allocator, weights_path);
            defer model.deinit();
            if (gpu_dev) |d| try model.uploadToGpu(d);

            const t0 = nowNs();
            switch (args.cmd) {
                .score => {
                    var res = try zdesign.esm_if1.score(allocator, &model, &st, gpu_dev);
                    defer res.deinit();
                    const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

                    if (args.dump_logprobs.len > 0) {
                        try writeFileBytes(args.dump_logprobs, std.mem.sliceAsBytes(res.log_probs));
                    }
                    const native_seq = try st.sequence(allocator);
                    defer allocator.free(native_seq);
                    if (args.json) {
                        try stdout.print(
                            "{{\"model\":\"esm_if1\",\"backend\":\"{s}\",\"length\":{d},\"vocab\":{d},\"valid_residues\":{d},\"mean_nll\":{d:.6},\"time_ms\":{d:.2},\"sequence\":\"{s}\"}}\n",
                            .{ backend_label, res.L, zdesign.esm_if1.VOCAB, res.valid_count, res.mean_nll, dt_ms, native_seq },
                        );
                    } else {
                        try stdout.print("model=esm_if1 backend={s} L={d} valid={d} mean_nll={d:.6} time_ms={d:.2}\n", .{
                            backend_label, res.L, res.valid_count, res.mean_nll, dt_ms,
                        });
                    }
                },
                .design => {
                    const fixed = try zdesign.structure.parseFixedPositions(allocator, &st, args.fixed_positions);
                    defer allocator.free(fixed);
                    const designs = try zdesign.esm_if1.design(
                        allocator,
                        &model,
                        &st,
                        fixed,
                        args.num_seqs,
                        args.temp,
                        args.seed,
                        gpu_dev,
                    );
                    defer {
                        for (designs) |*d| d.deinit();
                        allocator.free(designs);
                    }
                    const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
                    if (args.json) {
                        try stdout.print("{{\"model\":\"esm_if1\",\"backend\":\"{s}\",\"length\":{d},\"time_ms\":{d:.2},\"designs\":[", .{
                            backend_label, st.residues.len, dt_ms,
                        });
                        for (designs, 0..) |d, i| {
                            if (i > 0) try stdout.print(",", .{});
                            try stdout.print("{{\"id\":{d},\"score\":{d:.4},\"seq_recovery\":{d:.4},\"seq\":\"{s}\"}}", .{
                                i + 1, d.score, d.seq_recovery, d.seq,
                            });
                        }
                        try stdout.print("]}}\n", .{});
                    } else {
                        const native_seq = try st.sequence(allocator);
                        defer allocator.free(native_seq);
                        try stdout.print(">native model=esm_if1 backend={s} L={d} temp={d:.3} time_ms={d:.2}\n{s}\n", .{
                            backend_label, st.residues.len, args.temp, dt_ms, native_seq,
                        });
                        for (designs, 0..) |d, i| {
                            try stdout.print(">design_{d} score={d:.4} seq_recovery={d:.4}\n{s}\n", .{
                                i + 1, d.score, d.seq_recovery, d.seq,
                            });
                        }
                    }
                },
            }
        },
    }
    try stdout.flush();
}
