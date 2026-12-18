import struct
import numpy as np

# ==============================================================================
# 1. USER CONFIGURATION
# ==============================================================================
#solute_file = "adf101617.run.t21"  # Accepts .t21 (ADF) or .orcacosmo (ORCA)
#solvent_file = "acn.t21"          # Accepts .t21 (ADF) or .orcacosmo (ORCA)
PARAM_SET = "2013-ADF"             # Options: "2013-ADF" or "2013-DMol3"

T = 297.0                          # Temperature in K
x1 = 0.0                           # Solute mole fraction (0.0 = infinite dilution)

# Optional: Override surface areas (Å^2) in Staverman-Guggenheim with xtb SASA values.
# Set to None to use the default COSMO cavity surface area from the input file.
V_molar_solute = None              # e.g., 148.0 cm^3/mol (or None)
V_molar_solvent = None             # e.g., 52.86 cm^3/mol (or None)
Tb_solute = None                   # Optional normal boiling point (K) for Eq. S2
Tb_solvent = None                  # Optional normal boiling point (K) for Eq. S2

# Optional: Solid-Liquid Equilibrium (SLE) solubility parameters (set values to enable)
Tm_solute = 446                   # e.g., 446.0 K for ferrocene
dH_fus_kcal = 4.25                 # e.g., 4.25 kcal/mol for ferrocene
dCp_cal = 0.0                      # Optional delta_Cp in cal/(mol*K); defaults to 0.0
# ==============================================================================
# 2. COSMO-SAC (2013) PARAMETERS (Xiong et al., IECR 2014, Table 1)
# ==============================================================================
PARAMS_2013_ADF = {
    "a_eff": 6.4813,     # Å^2 (unrounded ADF internal value)
    "r_avg": 0.51,       # Å
    "c_es": 7877.13,     # kcal / (mol * Å^4 / e^2)
    "c_OHOH": 5786.72,   # kcal / (mol * Å^4 / e^2)
    "c_OHOT": 4707.75,   # kcal / (mol * Å^4 / e^2)
    "c_OTOT": 2739.58,   # kcal / (mol * Å^4 / e^2)
    "q_s": 0.57,         # dispersion surface scaling exponent (Eq. 15)
    "sigma_0": 0.01233,  # e / Å^2 (unrounded ADF internal value)
    "q_0": 79.352,       # Å^2 (unrounded ADF internal value)
    "z_coord": 10.0,     # coordination number (Eq. 16)
}

ATOM_PARAMS_2013_ADF = {
    "H":       (1.30,    338.0),
    "C.sp3":   (2.00,  29161.0),
    "C.sp2":   (2.00,  30952.0),
    "C.sp":    (2.00,  20686.0),
    "N.sp3":   (1.83,  23489.0),
    "N.sp2":   (1.83,  22663.0),
    "N.sp":    (1.83,   6390.0),
    "O.sp3-H": (1.72,   8527.0),
    "O.sp3":   (1.72,   8484.0),
    "O.sp2":   (1.72,   6737.0),
    "O.sp2-N": (1.72,  12145.0),
    "F":       (1.72,   8435.0),
    "P":       (2.12,  82512.0),
    "S":       (2.16,  56068.0),
    "Cl":      (2.05,  45065.0),
    "Br":      (2.16,  62948.0),
    "I":       (2.32, 105911.0),
    "Fe":      (1.32,      0.0),
}

PARAMS_2013_DMOL3 = {
    "a_eff": 7.90,       # Å^2
    "r_avg": 0.85,       # Å
    "c_es": 9254.0,      # kcal / (mol * Å^4 / e^2)
    "c_OHOH": 3947.0,    # kcal / (mol * Å^4 / e^2)
    "c_OHOT": 3311.0,    # kcal / (mol * Å^4 / e^2)
    "c_OTOT": 2086.0,    # kcal / (mol * Å^4 / e^2)
    "q_s": 0.62,         # dispersion surface scaling exponent (Eq. 15)
    "sigma_0": 0.006,    # e / Å^2
    "q_0": 79.53,        # Å^2
    "z_coord": 10.0,     # coordination number (Eq. 16)
}

ATOM_PARAMS_2013_DMOL3 = {
    "H":       (1.30,      0.0),
    "C.sp3":   (2.00,  42976.0),
    "C.sp2":   (2.00,  36380.0),
    "C.sp":    (2.00,  19708.0),
    "N.sp3":   (1.83,   6753.0),
    "N.sp2":   (1.83,  16031.0),
    "N.sp":    (1.83,   8252.0),
    "O.sp3-H": (1.72,   7799.0),
    "O.sp3":   (1.72,   4979.0),
    "O.sp2":   (1.72,   4497.0),
    "O.sp2-N": (1.72,  13501.0),
    "F":       (1.72,   7766.0),
    "P":       (2.12,  67738.0),
    "S":       (2.16,  59665.0),
    "Cl":      (2.05,  46518.0),
    "Br":      (2.16,  52577.0),
    "I":       (2.32, 115568.0),
    "Fe":      (1.80,      0.0),
}

MODEL_PARAMETERS = {
    "2013-ADF": {
        "universal": PARAMS_2013_ADF,
        "atomic": ATOM_PARAMS_2013_ADF,
    },
    "2013-DMol3": {
        "universal": PARAMS_2013_DMOL3,
        "atomic": ATOM_PARAMS_2013_DMOL3,
    },
}

R_KCAL = 1.98720425864083e-3      # kcal / (mol * K)
BOHR_TO_ANG = 0.529177210903
AVOGADRO = 6.02214076e23
# ==============================================================================
# 3. PURE-PYTHON BINARY ADF .t21 (KF FILE) READER (NO SCM LICENSE NEEDED)
# ==============================================================================
class PurePythonKFReader:
    """Lightweight reader for SCM ADF binary KF (.t21) files without plams."""

    def __init__(self, filepath):
        self.filepath = filepath
        with open(self.filepath, "rb") as f:
            self._raw = f.read()
        self._endian = "<" if struct.unpack("<i", self._raw[0:4])[0] in (4096, 8192, 128) else ">"
        self._block_size = 4096

    def read_variable_by_scan(self, section, variable):
        """Extracts data block associated with (section, variable) in KF format."""
        try:
            from scm.plams import KFFile
            return KFFile(self.filepath).read(section, variable)
        except Exception:
            pass

        sec_tag = section.encode("ascii").ljust(16, b" ")[:16]
        var_tag = variable.encode("ascii").ljust(16, b" ")[:16]
        data = self._raw
        endian = self._endian
        bs = self._block_size

        sec_idx = data.find(sec_tag)
        search_start = sec_idx if sec_idx != -1 else 0
        var_idx = data.find(var_tag, search_start)
        if var_idx == -1:
            var_idx = data.find(var_tag)
        if var_idx == -1:
            raise KeyError(f"Variable '{section}%{variable}' not found in {self.filepath}")

        meta = struct.unpack(endian + "4i", data[var_idx + 16:var_idx + 32])
        if meta[3] in (1, 2, 3, 4) and meta[0] >= 1:
            first_blk, _, vlen, vtype = meta
        else:
            vtype, vlen, first_blk, _ = meta

        byte_width = 8 if vtype == 2 else (4 if vtype in (1, 4) else 1)
        total_bytes = vlen * byte_width
        buf = bytearray()
        blk = first_blk - 1
        while len(buf) < total_bytes and (blk + 1) * bs <= len(data):
            buf.extend(data[blk * bs + 32:(blk + 1) * bs])
            blk += 1
        buf = bytes(buf[:total_bytes])

        if vtype == 1:
            vals = np.frombuffer(buf, dtype=endian + "i4")
            return int(vals[0]) if vlen == 1 else vals
        elif vtype == 2:
            vals = np.frombuffer(buf, dtype=endian + "f8")
            return float(vals[0]) if vlen == 1 else vals
        elif vtype == 3:
            return buf.decode("ascii", errors="ignore")
        elif vtype == 4:
            vals = np.frombuffer(buf, dtype=endian + "i4").astype(bool)
            return bool(vals[0]) if vlen == 1 else vals
        raise ValueError(f"Unsupported KF data type {vtype}")


def read_kf(kf, section, *candidate_vars):
    for var in candidate_vars:
        try:
            return kf.read_variable_by_scan(section, var)
        except Exception:
            continue
    raise KeyError(f"None of {candidate_vars} found in section '{section}'.")
# ==============================================================================
# 4. PARSE .t21 / .orcacosmo & COMPUTE 3-PART SIGMA-PROFILES + DISPERSION TERMS
# ==============================================================================
Z_MAP = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    15: "P", 16: "S", 17: "Cl", 23: "V", 24: "Cr",
    25: "Mn", 26: "Fe", 35: "Br", 44: "Ru", 53: "I",
}

COV_RAD = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "V": 1.53, "Cr": 1.39,
    "Mn": 1.61, "Fe": 1.52, "Br": 1.20, "Ru": 1.46, "I": 1.39,
}

TRANSITION_METALS = {"V", "Cr", "Mn", "Fe", "Ru"}


def estimate_molar_volume_cm3(vol_ang3, T, Tb=None):
    """
    Estimates liquid molar volume (cm^3/mol) from COSMO cavity volume (Å^3):
      - If Tb is provided: Eq. S2 (SI Page 5)
      - Otherwise: Room-temperature linear fit Fig. S2(b) (SI Page 4)
    """
    if Tb is not None and Tb > 0:
        Tr = T / Tb
        v_ang3_liq = (
            0.001040 * (Tr ** 2) * (vol_ang3 ** 2)
            + (0.224 * (Tr ** 2) + 1.16) * vol_ang3
            - 6.16
        )
    else:
        v_ang3_liq = 1.2798 * vol_ang3 + 7.7732
    return v_ang3_liq * AVOGADRO * 1e-24


def _build_sigma_profile_dict(atom_xyz, elements, coords, areas, charges, seg_atoms,
                              vol_ang3, param_set="2013-ADF"):
    """Shared geometry -> HB classification -> Eq. 12 -> Eq. 7 builder."""
    params = MODEL_PARAMETERS[param_set]["universal"]
    atom_table = MODEL_PARAMETERS[param_set]["atomic"]
    n_atoms = len(elements)

    dist_mat = np.linalg.norm(atom_xyz[:, None, :] - atom_xyz[None, :, :], axis=-1)
    adj = [[] for _ in range(n_atoms)]
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            cutoff = COV_RAD.get(elements[i], 0.8) + COV_RAD.get(elements[j], 0.8) + 0.35
            if dist_mat[i, j] <= cutoff:
                adj[i].append(j)
                adj[j].append(i)

    S_atom = np.zeros(n_atoms)
    for a_val, a_idx in zip(areas, seg_atoms):
        if 0 <= a_idx < n_atoms:
            S_atom[a_idx] += a_val

    qs = params["q_s"]
    atom_hb_class = []
    m_by_type = {}
    eps_over_R_by_type = {}

    for i, el in enumerate(elements):
        nbrs = adj[i]
        nbr_els = [elements[j] for j in nbrs]
        coord_num = len(nbrs)

        if el == "O":
            atom_hb_class.append("OH" if "H" in nbr_els else "OT")
        elif el in ("N", "F"):
            atom_hb_class.append("OT")
        elif el == "H":
            p_el = nbr_els[0] if nbr_els else "C"
            if p_el == "O":
                atom_hb_class.append("OH")
            elif p_el in ("N", "F"):
                atom_hb_class.append("OT")
            else:
                atom_hb_class.append("NHB")
        else:
            atom_hb_class.append("NHB")

        if el == "C":
            non_metal_cn = sum(1 for e in nbr_els if e not in TRANSITION_METALS)
            subtype = "C.sp3" if non_metal_cn >= 4 else ("C.sp2" if non_metal_cn == 3 else "C.sp")
        elif el == "N":
            subtype = "N.sp3" if coord_num >= 3 else ("N.sp2" if coord_num == 2 else "N.sp")
        elif el == "O":
            if "H" in nbr_els:
                subtype = "O.sp3-H"
            elif coord_num >= 2:
                subtype = "O.sp3"
            elif "N" in nbr_els:
                subtype = "O.sp2-N"
            else:
                subtype = "O.sp2"
        else:
            subtype = el

        R_el, eps_over_R = atom_table.get(subtype, (1.50, 0.0))
        S_a0 = 4.0 * np.pi * (R_el ** 2)
        m_a = (S_atom[i] / S_a0) ** qs if S_atom[i] > 0 else 0.0

        m_by_type[subtype] = m_by_type.get(subtype, 0.0) + m_a
        eps_over_R_by_type[subtype] = eps_over_R

    # Charge averaging (Eq. 12)
    r_avg = params["r_avg"]
    sigmas_raw = charges / areas
    r_seg2 = areas / np.pi
    r_eff2 = (r_seg2 * (r_avg ** 2)) / (r_seg2 + (r_avg ** 2))
    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    weights = r_eff2[None, :] * np.exp(-dist2 / (r_seg2[None, :] + (r_avg ** 2)))
    sigmas_avg = (weights @ sigmas_raw) / np.sum(weights, axis=1)

    # 3-part sigma-profile split with Gaussian HB probability (Eq. 7)
    grid = np.linspace(-0.025, 0.025, 51)
    d_sig = 0.001
    sig0 = params["sigma_0"]
    p_nhb, p_oh, p_ot = np.zeros(51), np.zeros(51), np.zeros(51)

    for s_val, a_val, a_idx in zip(sigmas_avg, areas, seg_atoms):
        s_clip = np.clip(s_val, -0.025, 0.0249999)
        idx = int(np.floor((s_clip - grid[0]) / d_sig))
        frac = (s_clip - grid[idx]) / d_sig

        hb_type = atom_hb_class[a_idx] if 0 <= a_idx < n_atoms else "NHB"
        w_hb = (1.0 - np.exp(-(s_val ** 2) / (2.0 * (sig0 ** 2)))) if hb_type in ("OH", "OT") else 0.0

        a_hb = a_val * w_hb
        a_nhb = a_val * (1.0 - w_hb)

        p_nhb[idx] += a_nhb * (1.0 - frac)
        p_nhb[idx + 1] += a_nhb * frac
        if hb_type == "OH":
            p_oh[idx] += a_hb * (1.0 - frac)
            p_oh[idx + 1] += a_hb * frac
        elif hb_type == "OT":
            p_ot[idx] += a_hb * (1.0 - frac)
            p_ot[idx + 1] += a_hb * frac

    p_total = p_nhb + p_oh + p_ot
    return {
        "grid": grid,
        "p_nhb": p_nhb,
        "p_oh": p_oh,
        "p_ot": p_ot,
        "p_total": p_total,
        "p3": np.concatenate([p_nhb, p_oh, p_ot]),
        "area": float(np.sum(areas)),
        "vol_ang3": vol_ang3,
        "m_by_type": m_by_type,
        "eps_over_R_by_type": eps_over_R_by_type,
    }
def parse_adf_t21_2013(t21_path, param_set="2013-ADF"):
    """Parses a binary SCM ADF .t21 file without an SCM license."""
    kf = PurePythonKFReader(t21_path)

    vol_ang3 = float(read_kf(kf, "COSMO", "Volume")) * (BOHR_TO_ANG ** 3)
    areas = np.array(read_kf(kf, "COSMO", "Segment Area", "Surface area"), dtype=float).flatten()
    charges = np.array(read_kf(kf, "COSMO", "Segment Charge", "Surface charge"), dtype=float).flatten()
    seg_atoms = np.array(read_kf(kf, "COSMO", "Segment Atom", "Surface atom"), dtype=int).flatten() - 1
    n_seg = len(areas)

    try:
        tot_area_kf = float(read_kf(kf, "COSMO", "Surface Area")) * (BOHR_TO_ANG ** 2)
        if np.isclose(np.sum(areas) * (BOHR_TO_ANG ** 2), tot_area_kf, rtol=1e-2):
            areas = areas * (BOHR_TO_ANG ** 2)
    except Exception:
        if np.sum(areas) < 10.0:
            areas = areas * (BOHR_TO_ANG ** 2)

    raw_coords = np.array(read_kf(kf, "COSMO", "Segment Coordinates", "Surface points"), dtype=float).flatten()
    atom_xyz = np.array(read_kf(kf, "Geometry", "xyz"), dtype=float).reshape(-1, 3) * BOHR_TO_ANG
    n_atoms = len(atom_xyz)

    cand_col = raw_coords.reshape(3, n_seg).T * BOHR_TO_ANG
    cand_row = raw_coords.reshape(n_seg, 3) * BOHR_TO_ANG
    min_d_col = np.min(np.linalg.norm(cand_col[:, None, :] - atom_xyz[None, :, :], axis=-1), axis=1)
    min_d_row = np.min(np.linalg.norm(cand_row[:, None, :] - atom_xyz[None, :, :], axis=-1), axis=1)
    coords = cand_col if np.std(min_d_col) < np.std(min_d_row) else cand_row

    try:
        z_list = np.array(read_kf(kf, "Geometry", "atomic numbers"), dtype=int).flatten()
        elements = [Z_MAP.get(int(z), "C") for z in z_list]
    except Exception:
        raw_types = read_kf(kf, "Geometry", "atomtype")
        tokens = raw_types.split() if isinstance(raw_types, str) else list(np.array(raw_types).flatten())
        if len(tokens) == n_atoms:
            elements = ["".join(c for c in t if c.isalpha()).capitalize() for t in tokens]
        else:
            idx_arr = np.array(read_kf(kf, "Geometry", "fragment and atomtype index"), dtype=int).flatten()
            type_indices = idx_arr[n_atoms:] - 1
            elements = ["".join(c for c in tokens[k] if c.isalpha()).capitalize() for k in type_indices]

    return _build_sigma_profile_dict(
        atom_xyz, elements, coords, areas, charges, seg_atoms, vol_ang3, param_set=param_set
    )

def parse_orcacosmo_2013(orcacosmo_path, param_set="2013-ADF"):
    """
    Parses an ORCA .orcacosmo file containing:
      - #XYZ_FILE (coordinates in Å)
      - # SURFACE POINTS (A.U.) (X, Y, Z in Bohr; area in Bohr^2; charge in e; atom index)
      - #COSMO_VOLUME / # Volume (in Bohr^3)
    """
    with open(orcacosmo_path, "r") as f:
        raw_lines = [line.strip() for line in f]

    vol_bohr3 = None
    atom_lines = []
    seg_lines = []
    mode = None
    xyz_skip = 0

    for line in raw_lines:
        if not line or line.startswith("#---") or line.startswith("---") or line.startswith("###"):
            continue

        if "# volume" in line.lower():
            try:
                first_tok, *_ = line.split()
                vol_bohr3 = float(first_tok)
            except ValueError:
                pass
            continue

        if line.startswith("#"):
            low = line.lower()
            if "volume" in low:
                mode = "volume"
            elif "xyz_file" in low:
                mode = "xyz"
                xyz_skip = 2  # skip atom count line and comment line
            elif "surface points" in low:
                mode = "segments"
            else:
                mode = None
            continue

        if mode == "volume":
            try:
                first_tok, *_ = line.split()
                vol_bohr3 = float(first_tok)
                mode = None
            except ValueError:
                pass
        elif mode == "xyz":
            if xyz_skip > 0:
                xyz_skip -= 1
                continue
            parts = line.split()
            if len(parts) >= 4:
                try:
                    c0, c1, c2, c3, *_ = parts
                    if c0.isalpha():
                        el = "".join(c for c in c0 if c.isalpha()).capitalize()
                        # #XYZ_FILE coordinates are already in Ångströms
                        xyz = [float(c1), float(c2), float(c3)]
                        atom_lines.append((el, xyz))
                except ValueError:
                    pass
        elif mode == "segments":
            parts = line.split()
            # Columns: X, Y, Z, area, potential, charge, w_leb, Switch_F, G_width, atom
            if len(parts) >= 10:
                try:
                    sx, sy, sz, s_area, _s_pot, s_chg, _w, _sw, _gw, s_atom, *_ = parts
                    x = float(sx) * BOHR_TO_ANG
                    y = float(sy) * BOHR_TO_ANG
                    z = float(sz) * BOHR_TO_ANG
                    area = float(s_area) * (BOHR_TO_ANG ** 2)
                    charge = float(s_chg)
                    atom_idx = int(s_atom)
                    seg_lines.append((x, y, z, area, charge, atom_idx))
                except ValueError:
                    pass

    if not atom_lines or not seg_lines:
        raise ValueError(
            f"Failed to parse atoms ({len(atom_lines)}) or segments ({len(seg_lines)}) from {orcacosmo_path}."
        )

    elements = [el for el, xyz in atom_lines]
    atom_xyz = np.array([xyz for el, xyz in atom_lines], dtype=float)
    n_atoms = len(elements)

    seg_arr = np.array(seg_lines, dtype=float)
    coords = seg_arr[:, 0:3]
    areas = seg_arr[:, 3]
    charges = seg_arr[:, 4]
    raw_atom_idx = seg_arr[:, 5].astype(int)

    if np.min(raw_atom_idx) >= 1 and np.max(raw_atom_idx) == n_atoms:
        seg_atoms = raw_atom_idx - 1
    else:
        seg_atoms = raw_atom_idx

    vol_ang3 = (
        vol_bohr3 * (BOHR_TO_ANG ** 3)
        if vol_bohr3 is not None
        else float(np.sum(areas) ** 1.5 / 6.0)
    )

    return _build_sigma_profile_dict(
        atom_xyz, elements, coords, areas, charges, seg_atoms, vol_ang3, param_set=param_set
    )

def load_cosmo_file(filepath, param_set="2013-ADF"):
    """Auto-detects .t21 (ADF) vs .orcacosmo (ORCA) input files."""
    if filepath.lower().endswith(".orcacosmo"):
        return parse_orcacosmo_2013(filepath, param_set=param_set)
    return parse_adf_t21_2013(filepath, param_set=param_set)
# ==============================================================================
# 5. COSMO-SAC (2013) ACTIVITY COEFFICIENT, SLE SOLUBILITY & EXPORT ENGINE
# ==============================================================================
def export_sigma_profiles(comp, prefix="molecule", save_csv=True, save_plot=False):
    """
    Exports the 3 separate COSMO-SAC (2013) sigma-profile components
    (NHB, OH, OT) and total profile to CSV and/or PNG.
    """
    grid = comp["grid"]
    area = comp["area"]
    p_nhb = comp["p_nhb"]
    p_oh = comp["p_oh"]
    p_ot = comp["p_ot"]
    p_tot = comp["p_total"]

    print(f"\n--- Sigma-Profile Surface Area Breakdown: {prefix} ---")
    print(f"  Non-HB Area : {np.sum(p_nhb):8.2f} Å² ({100.0 * np.sum(p_nhb) / area:5.1f}%)")
    print(f"  OH HB Area  : {np.sum(p_oh):8.2f} Å² ({100.0 * np.sum(p_oh) / area:5.1f}%)")
    print(f"  OT HB Area  : {np.sum(p_ot):8.2f} Å² ({100.0 * np.sum(p_ot) / area:5.1f}%)")
    print(f"  Total Area  : {area:8.2f} Å²")

    if save_csv:
        csv_name = f"{prefix}_sigma_profiles_2013.csv"
        header = (
            "sigma_e_A2,"
            "A_p_NHB_A2,A_p_OH_A2,A_p_OT_A2,A_p_total_A2,"
            "p_NHB_norm,p_OH_norm,p_OT_norm,p_total_norm"
        )
        data = np.column_stack([
            grid,
            p_nhb, p_oh, p_ot, p_tot,
            p_nhb / area, p_oh / area, p_ot / area, p_tot / area,
        ])
        np.savetxt(csv_name, data, delimiter=",", header=header, comments="", fmt="%.6f")
        print(f"  Saved CSV   : {csv_name}")

    if save_plot:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6.0), sharex=True)

        ax1.plot(grid, p_nhb, "k-", lw=1.6, label="Non-HB")
        ax1.plot(grid, p_tot, "k--", lw=1.0, alpha=0.6, label="Total")
        ax1.set_ylabel(r"$A_i \, p^{\mathrm{non-HB}}(\sigma)$ ($\mathrm{\AA}^2$)")
        ax1.legend(frameon=False)
        ax1.grid(alpha=0.25)

        ax2.plot(grid, p_oh, "r-", lw=1.6, label="OH (Hydroxyl HB)")
        ax2.plot(grid, p_ot, "b-", lw=1.6, label="OT (Other HB: N, O, F)")
        ax2.set_xlabel(r"$\sigma$ ($e/\mathrm{\AA}^2$)")
        ax2.set_ylabel(r"$A_i \, p^{\mathrm{hb}}(\sigma)$ ($\mathrm{\AA}^2$)")
        ax2.legend(frameon=False)
        ax2.grid(alpha=0.25)

        plt.tight_layout()
        png_name = f"{prefix}_sigma_profiles_2013.png"
        plt.savefig(png_name, dpi=300)
        plt.close(fig)
        print(f"  Saved Plot  : {png_name}")


def cosmosac_2013_adf_binary(comp1, comp2, x1, T, V1_cm3=None, V2_cm3=None,
                             Tb1=None, Tb2=None, param_set="2013-ADF"):
    p = MODEL_PARAMETERS[param_set]["universal"]
    a_eff = p["a_eff"]
    c_es = p["c_es"]
    c_hb = np.array([
        [0.0,         0.0,         0.0],
        [0.0, p["c_OHOH"], p["c_OHOT"]],
        [0.0, p["c_OHOT"], p["c_OTOT"]],
    ])

    grid = comp1["grid"]
    sig_all = np.tile(grid, 3)
    typ_all = np.repeat(np.arange(3), 51)
    s_m, s_n = sig_all[:, None], sig_all[None, :]
    t_m, t_n = typ_all[:, None], typ_all[None, :]

    # Eq. 9 & Eq. 11: Segment interaction energy Delta W
    w_es = c_es * ((s_m + s_n) ** 2)
    hb_mask = (t_m > 0) & (t_n > 0) & ((s_m * s_n) < 0)
    w_hb = np.where(hb_mask, c_hb[t_m, t_n] * ((s_m - s_n) ** 2), 0.0)
    exp_dw = np.exp(-(w_es - w_hb) / (R_KCAL * T))

    # Eq. 8: Self-consistent SAC solver
    def solve_segment_gamma(p_norm):
        gam = np.ones_like(p_norm)
        for _ in range(10000):
            gam_new = 1.0 / np.sum(p_norm[None, :] * gam[None, :] * exp_dw, axis=1)
            gam_new = 0.5 * gam + 0.5 * gam_new
            if np.max(np.abs(gam_new - gam)) < 1e-10:
                return gam_new
            gam = gam_new
        return gam

    x2 = 1.0 - x1
    A1, A2 = comp1["area"], comp2["area"]
    p1_norm = comp1["p3"] / A1
    p2_norm = comp2["p3"] / A2
    p_mix_norm = p2_norm if x1 <= 1e-12 else (x1 * comp1["p3"] + x2 * comp2["p3"]) / (x1 * A1 + x2 * A2)

    gam_seg_1 = solve_segment_gamma(p1_norm)
    gam_seg_mix = solve_segment_gamma(p_mix_norm)

    # 1) Residual contribution (Eq. 3)
    n_seg_1 = comp1["p3"] / a_eff
    ln_gam1_res = float(np.sum(n_seg_1 * (np.log(gam_seg_mix) - np.log(gam_seg_1))))

    # 2) Combinatorial contribution: Staverman-Guggenheim (Eq. 16)
    if V1_cm3 is not None:
        V1 = V1_cm3
    elif Tb1 is not None:
        V1 = estimate_molar_volume_cm3(comp1["vol_ang3"], T, Tb1)
    else:
        V1 = comp1["vol_ang3"] * AVOGADRO * 1e-24

    if V2_cm3 is not None:
        V2 = V2_cm3
    elif Tb2 is not None:
        V2 = estimate_molar_volume_cm3(comp2["vol_ang3"], T, Tb2)
    else:
        V2 = comp2["vol_ang3"] * AVOGADRO * 1e-24

    q1 = A1 / p["q_0"]
    q2 = A2 / p["q_0"]
    z = p["z_coord"]

    if x1 <= 1e-12:
        phi1_over_x1 = V1 / V2
        phi1_over_theta1 = (V1 / V2) / (q1 / q2)
    else:
        denom_v = x1 * V1 + x2 * V2
        denom_q = x1 * q1 + x2 * q2
        phi1_over_x1 = V1 / denom_v
        phi1_over_theta1 = (V1 / denom_v) / (q1 / denom_q)

    ln_gam1_comb = float(
        1.0 - phi1_over_x1 + np.log(phi1_over_x1)
        - 0.5 * z * q1 * (1.0 - phi1_over_theta1 + np.log(phi1_over_theta1))
    )

    # 3) Dispersion contribution (Eqs. 13-15 & SI Page 2)
    V1_ang3 = (V1 * 1e24) / AVOGADRO
    V2_ang3 = (V2 * 1e24) / AVOGADRO
    V_mix_ang3 = x1 * V1_ang3 + x2 * V2_ang3

    all_types = sorted(set(comp1["m_by_type"].keys()) | set(comp2["m_by_type"].keys()))
    m1 = np.array([comp1["m_by_type"].get(t, 0.0) for t in all_types])
    m2 = np.array([comp2["m_by_type"].get(t, 0.0) for t in all_types])
    eps_R = np.array([
        comp1["eps_over_R_by_type"].get(t, comp2["eps_over_R_by_type"].get(t, 0.0))
        for t in all_types
    ])
    eps_mat = np.sqrt(np.outer(eps_R, eps_R))

    x_vec = np.array([x1, x2])
    m_mat = np.vstack([m1, m2])
    m_mix_avg = x_vec @ m_mat

    term1_mix = (V1_ang3 / V_mix_ang3) * float(m_mix_avg @ eps_mat @ m_mix_avg)
    term2_mix = 2.0 * float(m1 @ eps_mat @ m_mix_avg)
    dA1_mix_over_RT = (term1_mix - term2_mix) / (T * V_mix_ang3)

    pure1_quad = float(m1 @ eps_mat @ m1)
    dA1_pure_over_RT = (pure1_quad - 2.0 * pure1_quad) / (T * V1_ang3)

    ln_gam1_dsp = float(dA1_mix_over_RT - dA1_pure_over_RT)
    ln_gam1_tot = ln_gam1_res + ln_gam1_comb + ln_gam1_dsp

    return ln_gam1_res, ln_gam1_comb, ln_gam1_dsp, ln_gam1_tot, V1, V2
def solve_sle_solubility(c1, c2, T, Tm, dH_fus_kcal, dCp_cal=0.0,
                         V1_cm3=None, V2_cm3=None, Tb1=None, Tb2=None,
                         param_set="2013-ADF"):
    """
    Solves Solid-Liquid Equilibrium (SLE) for saturated mole fraction x1:
      ln(x1 * gamma_1(x1, T)) = -(dH_fus / R)*(1/T - 1/Tm) - (dCp / R)*(1 - Tm/T + ln(Tm/T))
    """
    if T >= Tm:
        return 1.0, 0.0, 1.0, 0.0

    dCp_kcal = dCp_cal / 1000.0
    ideal_ln_x = (
        -(dH_fus_kcal / R_KCAL) * (1.0 / T - 1.0 / Tm)
        - (dCp_kcal / R_KCAL) * (1.0 - (Tm / T) + np.log(Tm / T))
    )

    _, _, _, ln_gam_inf, V1_used, V2_used = cosmosac_2013_adf_binary(
        c1, c2, x1=0.0, T=T, V1_cm3=V1_cm3, V2_cm3=V2_cm3,
        Tb1=Tb1, Tb2=Tb2, param_set=param_set
    )
    x_sol = float(np.clip(np.exp(ideal_ln_x - ln_gam_inf), 1e-12, 0.9999))

    ln_gam_x = ln_gam_inf
    for _ in range(200):
        _, _, _, ln_gam_x, V1_used, V2_used = cosmosac_2013_adf_binary(
            c1, c2, x1=x_sol, T=T, V1_cm3=V1_cm3, V2_cm3=V2_cm3,
            Tb1=Tb1, Tb2=Tb2, param_set=param_set
        )
        x_new = float(np.clip(np.exp(ideal_ln_x - ln_gam_x), 1e-12, 0.9999))
        if abs(x_new - x_sol) < 1e-9:
            x_sol = x_new
            break
        x_sol = 0.5 * x_sol + 0.5 * x_new

    V_mix_cm3 = x_sol * V1_used + (1.0 - x_sol) * V2_used
    molarity_M = (x_sol * 1000.0) / V_mix_cm3

    return x_sol, ln_gam_x, np.exp(ln_gam_x), molarity_M

# ==============================================================================
# 6. BATCH EXECUTE ACROSS ALL FRAME PAIRS & COMPUTE TRAJECTORY AVERAGES
# ==============================================================================
import csv
import glob
import os
import re

if __name__ == "__main__":
  # --- BATCH CONFIGURATION ---
  ORCA_DIR = "."  # Change to your folder path if .orcacosmo files are in a subfolder
  SAVE_SIGMA_PROFILES = (
      False  # Set to True if you want individual sigma-profile CSVs saved
  )
  # ---------------------------

  # Automatically find all solute files and sort numerically by frame number
  solute_files = glob.glob(
      os.path.join(ORCA_DIR, "cosmors_frame_*.solute.orcacosmo")
  )

  def extract_frame_num(filepath):
    match = re.search(r"cosmors_frame_(\d+)\.solute\.orcacosmo$", filepath)
    return int(match.group(1)) if match else -1

  solute_files = sorted(solute_files, key=extract_frame_num)

  if not solute_files:
    raise FileNotFoundError(
        f"No 'cosmors_frame_*.solute.orcacosmo' files found in '{ORCA_DIR}'."
    )

  results = []

  print(
      f"Found {len(solute_files)} pairs. Running COSMO-SAC ({PARAM_SET})..."
  )
  print("-" * 108)
  print(
      f"{'Frame':>6} | {'ln(γ)_res':>10} | {'ln(γ)_comb':>10} |"
      f" {'ln(γ)_disp':>10} | {'ln(γ)_tot':>10} | {'μ_ex (kcal)':>11} |"
      f" {'x_sat':>10} | {'Conc (M)':>9}"
  )
  print("-" * 108)

  for sol_path in solute_files:
    frame_id = extract_frame_num(sol_path)
    solv_path = sol_path.replace(".solute.orcacosmo", ".solvent.orcacosmo")

    if not os.path.exists(solv_path):
      print(
          f"Frame {frame_id}: Missing matching {os.path.basename(solv_path)} ->"
          " Skipped."
      )
      continue

    c1 = load_cosmo_file(sol_path, param_set=PARAM_SET)
    c2 = load_cosmo_file(solv_path, param_set=PARAM_SET)

    if SAVE_SIGMA_PROFILES:
      export_sigma_profiles(
          c1, prefix=f"frame_{frame_id}_solute", save_csv=True, save_plot=False
      )
      export_sigma_profiles(
          c2,
          prefix=f"frame_{frame_id}_solvent",
          save_csv=True,
          save_plot=False,
      )

    # 1) Activity coefficient contributions
    ln_res, ln_comb, ln_dsp, ln_tot, V1_used, V2_used = (
        cosmosac_2013_adf_binary(
            c1,
            c2,
            x1=x1,
            T=T,
            V1_cm3=V_molar_solute,
            V2_cm3=V_molar_solvent,
            Tb1=Tb_solute,
            Tb2=Tb_solvent,
            param_set=PARAM_SET,
        )
    )
    mu_ex_kcal = R_KCAL * T * ln_tot

    # 2) SLE Solubility calculation
    if Tm_solute is not None and dH_fus_kcal is not None:
      x_sat, ln_gam_sat, gam_sat, conc_M = solve_sle_solubility(
          c1,
          c2,
          T=T,
          Tm=Tm_solute,
          dH_fus_kcal=dH_fus_kcal,
          dCp_cal=dCp_cal,
          V1_cm3=V_molar_solute,
          V2_cm3=V_molar_solvent,
          Tb1=Tb_solute,
          Tb2=Tb_solvent,
          param_set=PARAM_SET,
      )
    else:
      x_sat, ln_gam_sat, gam_sat, conc_M = np.nan, np.nan, np.nan, np.nan

    print(
        f"{frame_id:6d} | {ln_res:10.4f} | {ln_comb:10.4f} | {ln_dsp:10.4f} |"
        f" {ln_tot:10.4f} | {mu_ex_kcal:11.4f} | {x_sat:10.6f} | {conc_M:9.4f}"
    )

    results.append({
        "Frame_ID": frame_id,
        "Solute_File": os.path.basename(sol_path),
        "Solvent_File": os.path.basename(solv_path),
        "ln_gamma_res": ln_res,
        "ln_gamma_comb": ln_comb,
        "ln_gamma_disp": ln_dsp,
        "ln_gamma_tot": ln_tot,
        "mu_ex_kcal_mol": mu_ex_kcal,
        "x_solubility": x_sat,
        "molar_solubility_M": conc_M,
    })

  print("-" * 108)

  # Save per-frame breakdown CSV
  per_pair_csv = "all_frames_cosmo_results_cosmosac_xiong_2014.csv"
  if results:
    with open(per_pair_csv, "w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
      writer.writeheader()
      writer.writerows(results)

    # Calculate and display ensemble averages & standard deviations
    metrics = [
        ("ln(gamma_1) residual", "ln_gamma_res"),
        ("ln(gamma_1) combinatorial", "ln_gamma_comb"),
        ("ln(gamma_1) dispersion", "ln_gamma_disp"),
        ("ln(gamma_1) TOTAL", "ln_gamma_tot"),
        ("Excess chem. potential (kcal/mol)", "mu_ex_kcal_mol"),
        ("SLE Solubility x_1 (mole frac)", "x_solubility"),
        ("SLE Molar Solubility (mol/L)", "molar_solubility_M"),
    ]

    print(
        f"\n=== TRAJECTORY ENSEMBLE AVERAGES (N = {len(results)} frames at T ="
        f" {T:.2f} K) ==="
    )
    print(f"{'Property':<36} | {'Mean':>12} | {'Std Dev':>12}")
    print("-" * 66)

    summary_rows = []
    for label, key in metrics:
      vals = np.array([r[key] for r in results], dtype=float)
      mean_val = float(np.nanmean(vals))
      std_val = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
      print(f"{label:<36} | {mean_val:12.6f} | {std_val:12.6f}")
      summary_rows.append(
          {"Property": label, "Mean": mean_val, "Std_Dev": std_val}
      )

    summary_csv = "trajectory_ensemble_averages_cosmosa_xiong_2014.csv"
    with open(summary_csv, "w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=["Property", "Mean", "Std_Dev"])
      writer.writeheader()
      writer.writerows(summary_rows)

    print("=" * 66)
    print(f"Saved individual frame results to : {per_pair_csv}")
    print(f"Saved ensemble averages to        : {summary_csv}")

