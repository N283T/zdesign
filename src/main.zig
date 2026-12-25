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
    pack,
    generate,
};

const Args = struct {
    cmd: Command,
    model: ModelKind = .proteinmpnn,
    input: []const u8 = "",
    weights: []const u8 = "",
    packer_weights: []const u8 = "",
    chains: []const u8 = "",
    ligand: []const u8 = "",
    ligand_sdf: []const u8 = "",
    fixed_positions: []const u8 = "",
    output: []const u8 = "",
    num_seqs: usize = 4,
    num_steps: usize = 4,
    num_samples: usize = 10,
    gen_length: usize = 80,
    gen_steps: usize = 200,
    gen_ode: bool = false,
    gen_noise_scale: f32 = 0.45,
    oracle_xt: []const u8 = "",
    oracle_t: f32 = 0.5,
    dump_vel: []const u8 = "",
    init_xyz14: []const u8 = "",
    dump_torsions: []const u8 = "",
    pack_sidechains: bool = false,
    temp: f32 = 0.1,
    seed: u64 = 37,
    device: zdesign.gpu.DeviceChoice = .cpu,
    backbone_only: bool = false,
    no_atom_context: bool = false,
    json: bool = false,
    dump_logprobs: []const u8 = "",
};

fn usage() void {
    std.debug.print(
        \\Usage: zdesign <design|score|pack|generate> [options]
        \\
        \\Commands:
        \\  score     Compute per-residue log-probabilities (proteinmpnn, solublempnn, ligandmpnn, esm_if1)
        \\  design    Autoregressive sequence design (optionally --pack-sidechains -o out.pdb)
        \\  pack      Pack all-atom sidechains with LigandMPNN packer (-o out.pdb)
        \\  generate  De novo protein backbone generation with Proteina 60M notri (--length N -o out.pdb)
        \\
        \\Common options:
        \\  --model <name>            proteinmpnn | solublempnn | ligandmpnn | esm_if1 (default: proteinmpnn)
        \\  --weights <path>          Path to .safetensors weights (auto-resolved in ~/.cache/zdesign/weights/)
        \\  --packer-weights <path>   Path to ligandmpnn_sc .safetensors for --pack-sidechains
        \\  --input <path>            Input .pdb or .cif structure
        \\  -o, --output <path>       Output .pdb path (pack, generate, design --pack-sidechains)
        \\  --chains <list>           Filter chains (e.g. A or A,B)
        \\  --ligand <resname>        Filter hetero ligand resname(s) for LigandMPNN (e.g. SRL)
        \\  --ligand-sdf <path>       Append ligand heavy atoms from a V2000 .sdf file
        \\  --fixed-positions <spec>  Fixed residues (e.g. A10,A12-15)
        \\  --num-seqs <N>            Number of sequences to design (default: 4)
        \\  --num-steps <N>           Sidechain packer denoising steps (default: 4)
        \\  --length <N>              Backbone length for generate (default: 80)
        \\  --steps <N>               Flow-matching steps for generate (default: 200)
        \\  --ode                     Use deterministic ODE (vf) sampling in generate
        \\  --noise-scale <F>         SDE noise scale in generate (default: 0.45)
        \\  --temp <T>                Sampling temperature (default: 0.1)
        \\  --seed <S>                RNG seed (default: 37)
        \\  --backbone-only           Unconditional scoring (ignore sequence context)
        \\  --no-atom-context         Disable hetero atom context in LigandMPNN
        \\  --device <dev>            auto | cuda | metal | cpu (default: cpu; --gpu = auto)
        \\  --cpu | --gpu             Alias for --device cpu / --device auto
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

fn defaultNamedWeight(allocator: std.mem.Allocator, fname: []const u8) ![]u8 {
    const home = std.c.getenv("HOME") orelse return error.MissingHome;
    return std.fmt.allocPrint(allocator, "{s}/.cache/zdesign/weights/{s}", .{ std.mem.span(home), fname });
}

fn readFileBytes(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    return try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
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
    else if (std.mem.eql(u8, cmd_str, "pack"))
        .pack
    else if (std.mem.eql(u8, cmd_str, "generate"))
        .generate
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
        } else if (std.mem.eql(u8, flag, "--packer-weights") and i + 1 < args_slice.len) {
            i += 1;
            a.packer_weights = args_slice[i];
        } else if ((std.mem.eql(u8, flag, "-o") or std.mem.eql(u8, flag, "--output")) and i + 1 < args_slice.len) {
            i += 1;
            a.output = args_slice[i];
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
        } else if (std.mem.eql(u8, flag, "--num-steps") and i + 1 < args_slice.len) {
            i += 1;
            a.num_steps = try std.fmt.parseInt(usize, args_slice[i], 10);
        } else if (std.mem.eql(u8, flag, "--length") and i + 1 < args_slice.len) {
            i += 1;
            a.gen_length = try std.fmt.parseInt(usize, args_slice[i], 10);
        } else if (std.mem.eql(u8, flag, "--steps") and i + 1 < args_slice.len) {
            i += 1;
            a.gen_steps = try std.fmt.parseInt(usize, args_slice[i], 10);
        } else if (std.mem.eql(u8, flag, "--noise-scale") and i + 1 < args_slice.len) {
            i += 1;
            a.gen_noise_scale = try std.fmt.parseFloat(f32, args_slice[i]);
        } else if (std.mem.eql(u8, flag, "--ode")) {
            a.gen_ode = true;
        } else if (std.mem.eql(u8, flag, "--oracle-xt") and i + 1 < args_slice.len) {
            i += 1;
            a.oracle_xt = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--oracle-t") and i + 1 < args_slice.len) {
            i += 1;
            a.oracle_t = try std.fmt.parseFloat(f32, args_slice[i]);
        } else if (std.mem.eql(u8, flag, "--dump-vel") and i + 1 < args_slice.len) {
            i += 1;
            a.dump_vel = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--init-xyz14") and i + 1 < args_slice.len) {
            i += 1;
            a.init_xyz14 = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--dump-torsions") and i + 1 < args_slice.len) {
            i += 1;
            a.dump_torsions = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--pack-sidechains")) {
            a.pack_sidechains = true;
        } else if (std.mem.eql(u8, flag, "--temp") and i + 1 < args_slice.len) {
            i += 1;
            a.temp = try std.fmt.parseFloat(f32, args_slice[i]);
        } else if (std.mem.eql(u8, flag, "--seed") and i + 1 < args_slice.len) {
            i += 1;
            a.seed = try std.fmt.parseInt(u64, args_slice[i], 10);
        } else if (std.mem.eql(u8, flag, "--dump-logprobs") and i + 1 < args_slice.len) {
            i += 1;
            a.dump_logprobs = args_slice[i];
        } else if (std.mem.eql(u8, flag, "--device") and i + 1 < args_slice.len) {
            i += 1;
            const dv = args_slice[i];
            if (std.mem.eql(u8, dv, "auto")) {
                a.device = .auto;
            } else if (std.mem.eql(u8, dv, "cuda")) {
                a.device = .cuda;
            } else if (std.mem.eql(u8, dv, "metal")) {
                a.device = .metal;
            } else if (std.mem.eql(u8, dv, "cpu")) {
                a.device = .cpu;
            } else {
                std.debug.print("Unknown --device '{s}' (expected auto|cuda|metal|cpu)\n", .{dv});
                return error.InvalidArgs;
            }
        } else if (std.mem.eql(u8, flag, "--gpu")) {
            a.device = .auto;
        } else if (std.mem.eql(u8, flag, "--cpu")) {
            a.device = .cpu;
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
    if (cmd != .generate and a.input.len == 0) {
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

    var gpu_dev_storage: ?zdesign.gpu.Device = null;
    defer if (gpu_dev_storage) |*d| d.deinit();
    var gpu_dev: ?*const zdesign.gpu.Device = null;
    if (args.device != .cpu) {
        if (zdesign.gpu.Device.open(args.device)) |d| {
            gpu_dev_storage = d;
            gpu_dev = &gpu_dev_storage.?;
        } else |err| {
            if (args.device == .auto) {
                std.debug.print("Note: GPU unavailable ({s}), falling back to CPU\n", .{@errorName(err)});
            } else {
                std.debug.print("Error: requested GPU backend '{s}' unavailable ({s})\n", .{ @tagName(args.device), @errorName(err) });
                return err;
            }
        }
    }

    const backend_label: []const u8 = if (gpu_dev) |d| d.name() else "CPU";

    var out_buf: [64 * 1024]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(init.io, &out_buf);
    const stdout = &stdout_w.interface;

    if (args.cmd == .generate) {
        const w_own: ?[]u8 = if (args.weights.len == 0) try defaultNamedWeight(allocator, "proteina_60m_notri.safetensors") else null;
        defer if (w_own) |w| allocator.free(w);
        const wp = if (w_own) |w| w else args.weights;
        var pmodel = try zdesign.proteina.Model.load(allocator, wp);
        defer pmodel.deinit();
        if (gpu_dev) |d| try pmodel.uploadToGpu(d);

        if (args.oracle_xt.len > 0) {
            const raw = try readFileBytes(allocator, args.oracle_xt);
            defer allocator.free(raw);
            const n_floats = raw.len / 4;
            const L = n_floats / 3;
            const xt = try allocator.alloc([3]f32, L);
            defer allocator.free(xt);
            const fslice: []const f32 = @as([*]const f32, @ptrCast(@alignCast(raw.ptr)))[0..n_floats];
            for (0..L) |i| xt[i] = .{ fslice[i * 3], fslice[i * 3 + 1], fslice[i * 3 + 2] };
            const pred = try allocator.alloc([3]f32, L);
            defer allocator.free(pred);

            const t0 = nowNs();
            if (gpu_dev) |d| {
                try zdesign.proteina.forwardStepGpu(&pmodel, d, xt, null, args.oracle_t, pred);
            } else {
                try zdesign.proteina.forwardStepCpu(allocator, &pmodel, xt, null, args.oracle_t, pred);
            }
            const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            if (args.dump_vel.len > 0) {
                try writeFileBytes(args.dump_vel, std.mem.sliceAsBytes(pred));
            }
            try stdout.print("{{\"model\":\"proteina_60m_notri\",\"backend\":\"{s}\",\"length\":{d},\"t\":{d:.4},\"time_ms\":{d:.2}}}\n", .{
                backend_label, L, args.oracle_t, dt_ms,
            });
            try stdout.flush();
            return;
        }

        const t0 = nowNs();
        const ca = try zdesign.proteina.generateCa(
            allocator,
            &pmodel,
            args.gen_length,
            args.gen_steps,
            args.seed,
            !args.gen_ode,
            args.gen_noise_scale,
            gpu_dev,
        );
        defer allocator.free(ca);
        const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

        if (args.output.len > 0) {
            try zdesign.proteina.writeBackbonePdbFromCa(allocator, args.output, ca);
        }
        if (args.json) {
            try stdout.print("{{\"model\":\"proteina_60m_notri\",\"backend\":\"{s}\",\"length\":{d},\"steps\":{d},\"mode\":\"{s}\",\"seed\":{d},\"time_ms\":{d:.2},\"output\":\"{s}\"}}\n", .{
                backend_label, args.gen_length, args.gen_steps, if (args.gen_ode) "ode" else "sde", args.seed, dt_ms, args.output,
            });
        } else {
            try stdout.print("model=proteina_60m_notri backend={s} L={d} steps={d} mode={s} time_ms={d:.2} output={s}\n", .{
                backend_label, args.gen_length, args.gen_steps, if (args.gen_ode) "ode" else "sde", dt_ms, args.output,
            });
        }
        try stdout.flush();
        return;
    }

    const weights_owned: ?[]u8 = if (args.weights.len == 0)
        (if (args.cmd == .pack) try defaultNamedWeight(allocator, "ligandmpnn_sc_v_32_002_16.safetensors") else try defaultWeightsPath(allocator, args.model))
    else
        null;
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

    if (args.cmd == .pack) {
        var pm = try zdesign.packer.Model.load(allocator, weights_path);
        defer pm.deinit();

        var init_xyz_buf: ?[][14][3]f32 = null;
        defer if (init_xyz_buf) |b| allocator.free(b);
        if (args.init_xyz14.len > 0) {
            const raw = try readFileBytes(allocator, args.init_xyz14);
            defer allocator.free(raw);
            const fslice: []const f32 = @as([*]const f32, @ptrCast(@alignCast(raw.ptr)))[0 .. raw.len / 4];
            const buf = try allocator.alloc([14][3]f32, st.residues.len);
            for (0..st.residues.len) |i| {
                for (0..14) |a| {
                    const base = (i * 14 + a) * 3;
                    buf[i][a] = .{ fslice[base], fslice[base + 1], fslice[base + 2] };
                }
            }
            init_xyz_buf = buf;
        }

        const t0 = nowNs();
        var pr = try zdesign.packer.pack(allocator, &pm, &st, null, args.num_steps, args.num_samples, args.seed, if (init_xyz_buf) |b| b else null);
        defer pr.deinit();
        const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

        if (args.dump_torsions.len > 0) {
            const out_all = try allocator.alloc(f32, 3 * pr.L * 12);
            defer allocator.free(out_all);
            @memcpy(out_all[0 .. pr.L * 12], pr.mean);
            @memcpy(out_all[pr.L * 12 .. 2 * pr.L * 12], pr.concentration);
            @memcpy(out_all[2 * pr.L * 12 .. 3 * pr.L * 12], pr.mix_logits);
            try writeFileBytes(args.dump_torsions, std.mem.sliceAsBytes(out_all));
        }
        if (args.output.len > 0) {
            try zdesign.packer.writePackedPdb(args.output, &st, &pr);
        }
        if (args.json) {
            try stdout.print("{{\"model\":\"ligandmpnn_sc\",\"length\":{d},\"steps\":{d},\"time_ms\":{d:.2},\"output\":\"{s}\"}}\n", .{
                pr.L, args.num_steps, dt_ms, args.output,
            });
        } else {
            try stdout.print("model=ligandmpnn_sc L={d} steps={d} time_ms={d:.2} output={s}\n", .{
                pr.L, args.num_steps, dt_ms, args.output,
            });
        }
        try stdout.flush();
        return;
    }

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
                    if (args.pack_sidechains and designs.len > 0 and args.output.len > 0) {
                        const pw_own: ?[]u8 = if (args.packer_weights.len == 0) try defaultNamedWeight(allocator, "ligandmpnn_sc_v_32_002_16.safetensors") else null;
                        defer if (pw_own) |w| allocator.free(w);
                        const pw = if (pw_own) |w| w else args.packer_weights;
                        var pm = try zdesign.packer.Model.load(allocator, pw);
                        defer pm.deinit();
                        const s_idx = try allocator.alloc(u8, st.residues.len);
                        defer allocator.free(s_idx);
                        for (designs[0].seq, 0..) |ch, idx| s_idx[idx] = zdesign.structure.aa1ToMpnnIdx(ch);
                        var pr = try zdesign.packer.pack(allocator, &pm, &st, s_idx, args.num_steps, args.num_samples, args.seed, null);
                        defer pr.deinit();
                        try zdesign.packer.writePackedPdb(args.output, &st, &pr);
                    }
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
                else => unreachable,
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
                    if (args.pack_sidechains and designs.len > 0 and args.output.len > 0) {
                        const pw_own: ?[]u8 = if (args.packer_weights.len == 0) try defaultNamedWeight(allocator, "ligandmpnn_sc_v_32_002_16.safetensors") else null;
                        defer if (pw_own) |w| allocator.free(w);
                        const pw = if (pw_own) |w| w else args.packer_weights;
                        var pm = try zdesign.packer.Model.load(allocator, pw);
                        defer pm.deinit();
                        const s_idx = try allocator.alloc(u8, st.residues.len);
                        defer allocator.free(s_idx);
                        for (designs[0].seq, 0..) |ch, idx| s_idx[idx] = zdesign.structure.aa1ToMpnnIdx(ch);
                        var pr = try zdesign.packer.pack(allocator, &pm, &st, s_idx, args.num_steps, args.num_samples, args.seed, null);
                        defer pr.deinit();
                        try zdesign.packer.writePackedPdb(args.output, &st, &pr);
                    }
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
                else => unreachable,
            }
        },
    }
    try stdout.flush();
}
