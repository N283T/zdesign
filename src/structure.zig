//! Pure-Zig PDB, mmCIF, and SDF structure reader for protein design.
//!
//! Extracts:
//!   - Protein backbone coordinates `N, CA, C, O` (plus optional missing-atom mask)
//!   - Amino-acid sequence (ProteinMPNN alphabet `ACDEFGHIKLMNPQRSTVWYX`)
//!   - Residue numbers (`resseq`), insertion codes, chain letters & chain indices
//!   - Non-protein, non-water hetero atoms (`Y` coords, `Y_t` atomic number 1..118, `resname`)
//!     for LigandMPNN context conditioning (metals, ligands, nucleotides, cofactors).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// ProteinMPNN / LigandMPNN canonical alphabet (indices 0..20).
pub const mpnn_alphabet = "ACDEFGHIKLMNPQRSTVWYX";

pub const Residue = struct {
    chain_id: u8,
    chain_idx: i32,
    resseq: i32,
    icode: u8,
    aa_idx: u8, // 0..20 in mpnn_alphabet
    aa_char: u8,
    n: [3]f32 = .{ 0, 0, 0 },
    ca: [3]f32 = .{ 0, 0, 0 },
    c: [3]f32 = .{ 0, 0, 0 },
    o: [3]f32 = .{ 0, 0, 0 },
    has_n: bool = false,
    has_ca: bool = false,
    has_c: bool = false,
    has_o: bool = false,
    b_factor_ca: f32 = 100.0,

    pub fn hasAllBackbone(self: Residue) bool {
        return self.has_n and self.has_ca and self.has_c and self.has_o;
    }

    pub fn hasNCaC(self: Residue) bool {
        return self.has_n and self.has_ca and self.has_c;
    }
};

pub const ContextAtom = struct {
    pos: [3]f32,
    element: u8, // atomic number Z (1..118), 0 if unknown
    resname: [8]u8 = @splat(0),
    resname_len: u8 = 0,
    chain_id: u8 = ' ',

    pub fn resName(self: *const ContextAtom) []const u8 {
        return self.resname[0..self.resname_len];
    }
};

pub const Structure = struct {
    allocator: Allocator,
    residues: []Residue,
    context_atoms: []ContextAtom,
    chain_ids: []u8,

    pub fn deinit(self: *Structure) void {
        self.allocator.free(self.residues);
        self.allocator.free(self.context_atoms);
        self.allocator.free(self.chain_ids);
        self.* = undefined;
    }

    pub fn sequence(self: *const Structure, allocator: Allocator) ![]u8 {
        const s = try allocator.alloc(u8, self.residues.len);
        for (self.residues, 0..) |r, i| s[i] = r.aa_char;
        return s;
    }
};

pub const LoadOptions = struct {
    /// Optional chain filter (e.g. "A" or "AB"). Empty means all chains.
    chains: []const u8 = "",
    /// Optional ligand residue name filter (e.g. "SRL", "ATP"). Empty means all non-protein non-water hetero atoms.
    ligand_resname: []const u8 = "",
    /// Include atoms with occupancy == 0.0 (LigandMPNN default is false).
    include_zero_occupancy: bool = false,
};

/// Element symbols indexed by atomic number (Z=1..118), uppercase, matching LigandMPNN's list.
const elements_upper = [_][]const u8{
    "H",  "HE", "LI", "BE", "B",  "C",  "N",  "O",  "F",  "NE",
    "NA", "MG", "AL", "SI", "P",  "S",  "CL", "AR", "K",  "CA",
    "SC", "TI", "V",  "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "GA", "GE", "AS", "SE", "BR", "KR", "RB", "SR", "Y",  "ZR",
    "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN",
    "SB", "TE", "I",  "XE", "CS", "BA", "LA", "CE", "PR", "ND",
    "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB",
    "LU", "HF", "TA", "W",  "RE", "OS", "IR", "PT", "AU", "HG",
    "TL", "PB", "BI", "PO", "AT", "RN", "FR", "RA", "AC", "TH",
    "PA", "U",  "NP", "PU", "AM", "CM", "BK", "CF", "ES", "FM",
    "MD", "NO", "LR", "RF", "DB", "SG", "BH", "HS", "MT", "DS",
    "RG", "CN", "NH", "FL", "MC", "LV", "TS", "OG",
};

pub fn symbolFromElement(z: u8) []const u8 {
    if (z >= 1 and z <= elements_upper.len) return elements_upper[z - 1];
    return "C";
}

pub fn elementFromSymbol(sym_raw: []const u8) u8 {
    const sym = std.mem.trim(u8, sym_raw, " \t\r\n");
    if (sym.len == 0 or sym[0] == '.' or sym[0] == '?') return 0;
    for (elements_upper, 1..) |e, z| {
        if (std.ascii.eqlIgnoreCase(sym, e)) return @intCast(z);
    }
    return 0;
}

pub fn inferElement(sym_raw: []const u8, atom_name: []const u8) u8 {
    const z = elementFromSymbol(sym_raw);
    if (z != 0) return z;
    var buf: [2]u8 = undefined;
    var blen: usize = 0;
    for (atom_name) |ch| {
        if (std.ascii.isAlphabetic(ch)) {
            buf[blen] = ch;
            blen += 1;
            if (blen == 2) break;
        }
    }
    if (blen >= 2) {
        const two_char = [_][]const u8{
            "CL", "FE", "BR", "SE", "ZN", "MG", "MN", "CU", "CO", "NI",
            "NA", "LI", "SI", "AS", "RB", "SR", "MO", "AG", "CD", "SN",
            "CS", "BA", "PT", "AU", "HG", "PB", "CA",
        };
        for (two_char) |tm| {
            if (std.ascii.eqlIgnoreCase(buf[0..2], tm)) {
                return elementFromSymbol(buf[0..2]);
            }
        }
    }
    if (blen >= 1) return elementFromSymbol(buf[0..1]);
    return 6;
}

pub fn res3ToAa1(comp: []const u8) ?u8 {
    if (comp.len != 3) return null;
    const map = .{
        .{ "ALA", 'A' }, .{ "CYS", 'C' }, .{ "ASP", 'D' }, .{ "GLU", 'E' }, .{ "PHE", 'F' },
        .{ "GLY", 'G' }, .{ "HIS", 'H' }, .{ "ILE", 'I' }, .{ "LYS", 'K' }, .{ "LEU", 'L' },
        .{ "MET", 'M' }, .{ "ASN", 'N' }, .{ "PRO", 'P' }, .{ "GLN", 'Q' }, .{ "ARG", 'R' },
        .{ "SER", 'S' }, .{ "THR", 'T' }, .{ "VAL", 'V' }, .{ "TRP", 'W' }, .{ "TYR", 'Y' },
        .{ "MSE", 'M' },
    };
    inline for (map) |kv| {
        if (std.ascii.eqlIgnoreCase(comp, kv[0])) return kv[1];
    }
    return null;
}

pub fn aa1ToMpnnIdx(ch: u8) u8 {
    const up = std.ascii.toUpper(ch);
    for (mpnn_alphabet, 0..) |a, i| {
        if (a == up) return @intCast(i);
    }
    return 20; // 'X'
}

fn isWater(comp: []const u8) bool {
    return std.ascii.eqlIgnoreCase(comp, "HOH") or
        std.ascii.eqlIgnoreCase(comp, "WAT") or
        std.ascii.eqlIgnoreCase(comp, "DOD") or
        std.ascii.eqlIgnoreCase(comp, "SOL") or
        std.ascii.eqlIgnoreCase(comp, "AHOH") or
        std.ascii.eqlIgnoreCase(comp, "BHOH");
}

fn chainAllowed(filter: []const u8, chain_id: u8) bool {
    if (filter.len == 0) return true;
    for (filter) |c| {
        if (c == ',' or c == ' ') continue;
        if (c == chain_id) return true;
    }
    return false;
}

fn resnameAllowed(filter: []const u8, resname: []const u8) bool {
    if (filter.len == 0) return true;
    var it = std.mem.splitScalar(u8, filter, ',');
    while (it.next()) |tok_raw| {
        const tok = std.mem.trim(u8, tok_raw, " \t");
        if (tok.len == 0) continue;
        if (std.ascii.eqlIgnoreCase(tok, resname)) return true;
    }
    return false;
}

const ResKey = struct {
    chain_id: u8,
    resseq: i32,
    icode: u8,
};

fn getOrAddChain(allocator: Allocator, chains: *std.ArrayList(u8), chain_id: u8) !i32 {
    for (chains.items, 0..) |c, i| {
        if (c == chain_id) return @intCast(i);
    }
    const idx: i32 = @intCast(chains.items.len);
    try chains.append(allocator, chain_id);
    return idx;
}

pub fn loadFile(allocator: Allocator, path: []const u8, opts: LoadOptions) !Structure {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);
    if (std.ascii.endsWithIgnoreCase(path, ".pdb") or std.ascii.endsWithIgnoreCase(path, ".ent")) {
        return parsePdb(allocator, raw, opts);
    }
    return parseCif(allocator, raw, opts);
}

/// Append heavy atoms from a V2000 SDF file as ligand context atoms.
pub fn appendSdfContext(allocator: Allocator, st: *Structure, path: []const u8, resname: []const u8) !void {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);

    var extra: std.ArrayList(ContextAtom) = .empty;
    defer extra.deinit(allocator);
    try extra.appendSlice(allocator, st.context_atoms);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    var line_idx: usize = 0;
    var n_atoms: usize = 0;
    var rn_buf: [8]u8 = @splat(0);
    const rn_len = @min(resname.len, 8);
    @memcpy(rn_buf[0..rn_len], resname[0..rn_len]);

    while (lines.next()) |line_raw| : (line_idx += 1) {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line_idx < 3) continue;
        if (line_idx == 3) {
            if (line.len < 3) break;
            n_atoms = std.fmt.parseInt(usize, std.mem.trim(u8, line[0..3], " "), 10) catch break;
            continue;
        }
        if (line_idx >= 4 + n_atoms) break;
        if (line.len < 34) continue;
        const x = std.fmt.parseFloat(f32, std.mem.trim(u8, line[0..10], " ")) catch continue;
        const y = std.fmt.parseFloat(f32, std.mem.trim(u8, line[10..20], " ")) catch continue;
        const z = std.fmt.parseFloat(f32, std.mem.trim(u8, line[20..30], " ")) catch continue;
        const sym = std.mem.trim(u8, line[31..@min(line.len, 34)], " ");
        const elem = elementFromSymbol(sym);
        if (elem <= 1) continue;
        try extra.append(allocator, .{
            .pos = .{ x, y, z },
            .element = elem,
            .resname = rn_buf,
            .resname_len = @intCast(rn_len),
            .chain_id = 'L',
        });
    }

    allocator.free(st.context_atoms);
    st.context_atoms = try extra.toOwnedSlice(allocator);
}

fn assignBackboneAtom(res: *Residue, aname: []const u8, pos: [3]f32, bfac: f32) void {
    if (std.mem.eql(u8, aname, "N") and !res.has_n) {
        res.n = pos;
        res.has_n = true;
    } else if (std.mem.eql(u8, aname, "CA") and !res.has_ca) {
        res.ca = pos;
        res.has_ca = true;
        res.b_factor_ca = bfac;
    } else if (std.mem.eql(u8, aname, "C") and !res.has_c) {
        res.c = pos;
        res.has_c = true;
    } else if (std.mem.eql(u8, aname, "O") and !res.has_o) {
        res.o = pos;
        res.has_o = true;
    }
}

pub fn parsePdb(allocator: Allocator, text: []const u8, opts: LoadOptions) !Structure {
    var residues: std.ArrayList(Residue) = .empty;
    errdefer residues.deinit(allocator);
    var context_atoms: std.ArrayList(ContextAtom) = .empty;
    errdefer context_atoms.deinit(allocator);
    var chain_ids: std.ArrayList(u8) = .empty;
    errdefer chain_ids.deinit(allocator);
    var res_map: std.AutoHashMapUnmanaged(ResKey, usize) = .empty;
    defer res_map.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    var seen_model = false;
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (std.mem.startsWith(u8, line, "ENDMDL")) {
            if (seen_model) break;
            continue;
        }
        if (std.mem.startsWith(u8, line, "MODEL")) {
            if (seen_model) break;
            seen_model = true;
            continue;
        }
        const is_atom = std.mem.startsWith(u8, line, "ATOM  ");
        const is_het = std.mem.startsWith(u8, line, "HETATM");
        if (!is_atom and !is_het) continue;
        if (line.len < 54) continue;

        const alt = line[16];
        if (alt != ' ' and alt != 'A' and alt != '1') continue;

        const occ: f32 = if (line.len >= 60)
            (std.fmt.parseFloat(f32, std.mem.trim(u8, line[54..60], " ")) catch 1.0)
        else
            1.0;
        if (!opts.include_zero_occupancy and occ <= 0.0) continue;

        const bfac: f32 = if (line.len >= 66)
            (std.fmt.parseFloat(f32, std.mem.trim(u8, line[60..66], " ")) catch 100.0)
        else
            100.0;

        const aname = std.mem.trim(u8, line[12..16], " ");
        const comp = std.mem.trim(u8, line[17..20], " ");
        if (isWater(comp)) continue;

        const chain_id: u8 = if (line[21] == ' ') 'A' else line[21];
        if (!chainAllowed(opts.chains, chain_id)) continue;

        const resseq = std.fmt.parseInt(i32, std.mem.trim(u8, line[22..26], " "), 10) catch 1;
        const icode: u8 = if (line.len > 26 and line[26] != ' ') line[26] else ' ';
        const x = std.fmt.parseFloat(f32, std.mem.trim(u8, line[30..38], " ")) catch continue;
        const y = std.fmt.parseFloat(f32, std.mem.trim(u8, line[38..46], " ")) catch continue;
        const z = std.fmt.parseFloat(f32, std.mem.trim(u8, line[46..54], " ")) catch continue;
        const elem_str = if (line.len >= 78) line[76..78] else "";
        const elem = inferElement(elem_str, aname);

        // Treat canonical amino acids + MSE (even when tagged HETATM) as protein residues.
        const maybe_aa1 = res3ToAa1(comp);
        if (maybe_aa1 != null and (is_atom or std.ascii.eqlIgnoreCase(comp, "MSE"))) {
            const aa1 = maybe_aa1.?;
            const key: ResKey = .{ .chain_id = chain_id, .resseq = resseq, .icode = icode };
            const ridx = if (res_map.get(key)) |idx| idx else blk: {
                const cidx = try getOrAddChain(allocator, &chain_ids, chain_id);
                const idx = residues.items.len;
                try residues.append(allocator, .{
                    .chain_id = chain_id,
                    .chain_idx = cidx,
                    .resseq = resseq,
                    .icode = icode,
                    .aa_idx = aa1ToMpnnIdx(aa1),
                    .aa_char = aa1,
                });
                try res_map.put(allocator, key, idx);
                break :blk idx;
            };
            assignBackboneAtom(&residues.items[ridx], aname, .{ x, y, z }, bfac);
        } else {
            // Non-protein context atom (ligand, metal, nucleotide, cofactor).
            if (elem <= 1) continue; // skip H and unknown
            if (!resnameAllowed(opts.ligand_resname, comp)) continue;
            var rn_buf: [8]u8 = @splat(0);
            const rn_len = @min(comp.len, 8);
            @memcpy(rn_buf[0..rn_len], comp[0..rn_len]);
            try context_atoms.append(allocator, .{
                .pos = .{ x, y, z },
                .element = elem,
                .resname = rn_buf,
                .resname_len = @intCast(rn_len),
                .chain_id = chain_id,
            });
        }
    }

    return .{
        .allocator = allocator,
        .residues = try residues.toOwnedSlice(allocator),
        .context_atoms = try context_atoms.toOwnedSlice(allocator),
        .chain_ids = try chain_ids.toOwnedSlice(allocator),
    };
}

fn nextCifToken(line: []const u8, pos: *usize) ?[]const u8 {
    var i = pos.*;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t' or line[i] == '\r')) i += 1;
    if (i >= line.len or line[i] == '#') {
        pos.* = line.len;
        return null;
    }
    if (line[i] == '\'' or line[i] == '"') {
        const q = line[i];
        i += 1;
        const start = i;
        while (i < line.len) : (i += 1) {
            if (line[i] == q and (i + 1 == line.len or line[i + 1] == ' ' or line[i + 1] == '\t' or line[i + 1] == '\r')) {
                const tok = line[start..i];
                pos.* = i + 1;
                return tok;
            }
        }
        pos.* = line.len;
        return line[start..];
    }
    const start = i;
    while (i < line.len and line[i] != ' ' and line[i] != '\t' and line[i] != '\r') i += 1;
    pos.* = i;
    return line[start..i];
}

pub fn parseCif(allocator: Allocator, text: []const u8, opts: LoadOptions) !Structure {
    var residues: std.ArrayList(Residue) = .empty;
    errdefer residues.deinit(allocator);
    var context_atoms: std.ArrayList(ContextAtom) = .empty;
    errdefer context_atoms.deinit(allocator);
    var chain_ids: std.ArrayList(u8) = .empty;
    errdefer chain_ids.deinit(allocator);
    var res_map: std.AutoHashMapUnmanaged(ResKey, usize) = .empty;
    defer res_map.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    var in_loop = false;
    var in_atom_site = false;
    var reading_rows = false;
    var n_cols: usize = 0;

    var col_group: ?usize = null;
    var col_elem: ?usize = null;
    var col_atom: ?usize = null;
    var col_auth_atom: ?usize = null;
    var col_alt: ?usize = null;
    var col_comp: ?usize = null;
    var col_asym: ?usize = null;
    var col_auth_asym: ?usize = null;
    var col_seq: ?usize = null;
    var col_auth_seq: ?usize = null;
    var col_ins: ?usize = null;
    var col_x: ?usize = null;
    var col_y: ?usize = null;
    var col_z: ?usize = null;
    var col_occ: ?usize = null;
    var col_bfac: ?usize = null;
    var col_model: ?usize = null;
    var first_model_num: ?[]const u8 = null;

    var cols_buf: [128][]const u8 = undefined;

    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;

        if (std.mem.eql(u8, line, "loop_")) {
            if (reading_rows and in_atom_site) break;
            in_loop = true;
            in_atom_site = false;
            reading_rows = false;
            n_cols = 0;
            continue;
        }
        if (line[0] == '#') {
            if (reading_rows and in_atom_site) break;
            in_loop = false;
            continue;
        }
        if (in_loop and line[0] == '_') {
            if (std.mem.startsWith(u8, line, "_atom_site.")) {
                in_atom_site = true;
                const field = line["_atom_site.".len..];
                if (std.mem.eql(u8, field, "group_PDB")) col_group = n_cols else if (std.mem.eql(u8, field, "type_symbol")) col_elem = n_cols else if (std.mem.eql(u8, field, "label_atom_id")) col_atom = n_cols else if (std.mem.eql(u8, field, "auth_atom_id")) col_auth_atom = n_cols else if (std.mem.eql(u8, field, "label_alt_id")) col_alt = n_cols else if (std.mem.eql(u8, field, "label_comp_id")) col_comp = n_cols else if (std.mem.eql(u8, field, "label_asym_id")) col_asym = n_cols else if (std.mem.eql(u8, field, "auth_asym_id")) col_auth_asym = n_cols else if (std.mem.eql(u8, field, "label_seq_id")) col_seq = n_cols else if (std.mem.eql(u8, field, "auth_seq_id")) col_auth_seq = n_cols else if (std.mem.eql(u8, field, "pdbx_PDB_ins_code")) col_ins = n_cols else if (std.mem.eql(u8, field, "Cartn_x")) col_x = n_cols else if (std.mem.eql(u8, field, "Cartn_y")) col_y = n_cols else if (std.mem.eql(u8, field, "Cartn_z")) col_z = n_cols else if (std.mem.eql(u8, field, "occupancy")) col_occ = n_cols else if (std.mem.eql(u8, field, "B_iso_or_equiv")) col_bfac = n_cols else if (std.mem.eql(u8, field, "pdbx_PDB_model_num")) col_model = n_cols;
            }
            n_cols += 1;
            continue;
        }

        if (in_loop and in_atom_site) {
            if (line[0] == '_' or std.mem.startsWith(u8, line, "data_")) break;
            reading_rows = true;
            var pos: usize = 0;
            var c: usize = 0;
            while (c < n_cols and c < cols_buf.len) {
                const tok = nextCifToken(line, &pos) orelse break;
                cols_buf[c] = tok;
                c += 1;
            }
            if (c < n_cols) continue;

            if (col_model) |cm| {
                if (first_model_num == null) first_model_num = cols_buf[cm];
                if (!std.mem.eql(u8, cols_buf[cm], first_model_num.?)) continue;
            }
            if (col_alt) |ca| {
                const alt = cols_buf[ca];
                if (!std.mem.eql(u8, alt, ".") and !std.mem.eql(u8, alt, "?") and !std.mem.eql(u8, alt, "A")) continue;
            }
            const occ: f32 = if (col_occ) |co| (std.fmt.parseFloat(f32, cols_buf[co]) catch 1.0) else 1.0;
            if (!opts.include_zero_occupancy and occ <= 0.0) continue;
            const bfac: f32 = if (col_bfac) |cb| (std.fmt.parseFloat(f32, cols_buf[cb]) catch 100.0) else 100.0;

            const comp = if (col_comp) |cc| cols_buf[cc] else continue;
            if (isWater(comp)) continue;

            const asym_str = if (col_auth_asym) |ca| cols_buf[ca] else if (col_asym) |ca| cols_buf[ca] else "A";
            const chain_id: u8 = if (asym_str.len > 0) asym_str[0] else 'A';
            if (!chainAllowed(opts.chains, chain_id)) continue;

            const aname = if (col_atom) |ca| cols_buf[ca] else if (col_auth_atom) |ca| cols_buf[ca] else continue;
            const elem_str = if (col_elem) |ce| cols_buf[ce] else "";
            const elem = inferElement(elem_str, aname);

            const group = if (col_group) |cg| cols_buf[cg] else "ATOM";
            const is_atom = std.mem.eql(u8, group, "ATOM");

            var resseq: i32 = 1;
            if (col_auth_seq) |cas| {
                resseq = std.fmt.parseInt(i32, cols_buf[cas], 10) catch blk: {
                    if (col_seq) |cs| break :blk std.fmt.parseInt(i32, cols_buf[cs], 10) catch 1;
                    break :blk 1;
                };
            } else if (col_seq) |cs| {
                resseq = std.fmt.parseInt(i32, cols_buf[cs], 10) catch 1;
            }

            var icode: u8 = ' ';
            if (col_ins) |ci| {
                const s = cols_buf[ci];
                if (s.len > 0 and s[0] != '.' and s[0] != '?') icode = s[0];
            }

            const x = if (col_x) |cx| (std.fmt.parseFloat(f32, cols_buf[cx]) catch continue) else continue;
            const y = if (col_y) |cy| (std.fmt.parseFloat(f32, cols_buf[cy]) catch continue) else continue;
            const z = if (col_z) |cz| (std.fmt.parseFloat(f32, cols_buf[cz]) catch continue) else continue;

            const maybe_aa1 = res3ToAa1(comp);
            if (maybe_aa1 != null and (is_atom or std.ascii.eqlIgnoreCase(comp, "MSE"))) {
                const aa1 = maybe_aa1.?;
                const key: ResKey = .{ .chain_id = chain_id, .resseq = resseq, .icode = icode };
                const ridx = if (res_map.get(key)) |idx| idx else blk: {
                    const cidx = try getOrAddChain(allocator, &chain_ids, chain_id);
                    const idx = residues.items.len;
                    try residues.append(allocator, .{
                        .chain_id = chain_id,
                        .chain_idx = cidx,
                        .resseq = resseq,
                        .icode = icode,
                        .aa_idx = aa1ToMpnnIdx(aa1),
                        .aa_char = aa1,
                    });
                    try res_map.put(allocator, key, idx);
                    break :blk idx;
                };
                assignBackboneAtom(&residues.items[ridx], aname, .{ x, y, z }, bfac);
            } else {
                if (elem <= 1) continue;
                if (!resnameAllowed(opts.ligand_resname, comp)) continue;
                var rn_buf: [8]u8 = @splat(0);
                const rn_len = @min(comp.len, 8);
                @memcpy(rn_buf[0..rn_len], comp[0..rn_len]);
                try context_atoms.append(allocator, .{
                    .pos = .{ x, y, z },
                    .element = elem,
                    .resname = rn_buf,
                    .resname_len = @intCast(rn_len),
                    .chain_id = chain_id,
                });
            }
        }
    }

    return .{
        .allocator = allocator,
        .residues = try residues.toOwnedSlice(allocator),
        .context_atoms = try context_atoms.toOwnedSlice(allocator),
        .chain_ids = try chain_ids.toOwnedSlice(allocator),
    };
}

/// Parse `--fixed-positions` spec like `"A10,A12-15,B3"` or `"10,12-15"` (empty chain matches all).
/// Returns a `bool` mask of length `st.residues.len` where `true` = fixed, `false` = designable.
pub fn parseFixedPositions(allocator: Allocator, st: *const Structure, spec: []const u8) ![]bool {
    const fixed = try allocator.alloc(bool, st.residues.len);
    @memset(fixed, false);
    if (spec.len == 0) return fixed;

    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, " \t");
        if (tok.len == 0) continue;
        var chain_filter: ?u8 = null;
        var rest = tok;
        if (std.ascii.isAlphabetic(tok[0])) {
            chain_filter = tok[0];
            rest = tok[1..];
        }
        var lo: i32 = 0;
        var hi: i32 = 0;
        if (std.mem.indexOfScalar(u8, rest, '-')) |dash| {
            lo = std.fmt.parseInt(i32, rest[0..dash], 10) catch continue;
            hi = std.fmt.parseInt(i32, rest[dash + 1 ..], 10) catch continue;
        } else {
            lo = std.fmt.parseInt(i32, rest, 10) catch continue;
            hi = lo;
        }
        for (st.residues, 0..) |r, i| {
            if (chain_filter) |cf| {
                if (r.chain_id != cf) continue;
            }
            if (r.resseq >= lo and r.resseq <= hi) fixed[i] = true;
        }
    }
    return fixed;
}

test "parsePdb extracts backbone and ligand" {
    const alloc = std.testing.allocator;
    const sample =
        \\ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 10.00           N
        \\ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00 12.00           C
        \\ATOM      3  C   ALA A   1       2.500   3.000   3.000  1.00 11.00           C
        \\ATOM      4  O   ALA A   1       2.000   4.000   3.000  1.00 11.00           O
        \\HETATM    5 ZN    ZN A 100       5.000   5.000   5.000  1.00 20.00          ZN
        \\HETATM    6  O   HOH A 200       8.000   8.000   8.000  1.00 30.00           O
        \\
    ;
    var st = try parsePdb(alloc, sample, .{});
    defer st.deinit();
    try std.testing.expectEqual(@as(usize, 1), st.residues.len);
    try std.testing.expectEqual(@as(u8, 'A'), st.residues[0].aa_char);
    try std.testing.expect(st.residues[0].hasAllBackbone());
    try std.testing.expectEqual(@as(usize, 1), st.context_atoms.len);
    try std.testing.expectEqual(@as(u8, 30), st.context_atoms[0].element);
}
