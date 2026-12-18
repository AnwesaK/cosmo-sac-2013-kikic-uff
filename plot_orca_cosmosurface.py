import csv
import glob
import os
import re
import sys
from operator import itemgetter
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import plotly.graph_objects as go
from scipy.stats import pearsonr

BOHR_TO_ANG = 0.529177210903
BOHR2_TO_ANG2 = BOHR_TO_ANG ** 2
EXPORT_ALL_HTML = False

SUMMARY_CSV = "exact_side_by_side_comparison_42frames.csv"
MERGED_OUT_CSV = "merged_42frames_cavity_vdd_cosmosac.csv"


def parse_orcacosmo(filepath):
    """Parse #XYZ_FILE (in Angstrom) and # SURFACE POINTS (A.U.) from ORCA .orcacosmo."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Missing file: '{filepath}'")

    with open(filepath, "r") as f:
        lines = f.readlines()

    atoms = []
    segments = []
    n_lines = len(lines)
    i = 0

    get_atom_cols = itemgetter(0, 1, 2, 3)
    get_seg_cols = itemgetter(0, 1, 2, 3, 5, 9)

    while i < n_lines:
        s = lines[i].strip()
        if s == "#XYZ_FILE":
            natoms = int(lines[i + 1].strip())
            for k in range(natoms):
                el, xs, ys, zs = get_atom_cols(lines[i + 3 + k].split())
                atoms.append((el.capitalize(), float(xs), float(ys), float(zs)))
            i += 3 + natoms
            continue

        if s.startswith("# SURFACE POINTS"):
            i += 1
            while i < n_lines:
                row_str = lines[i].strip()
                if not row_str or row_str.startswith("#") or row_str.startswith("-"):
                    i += 1
                    continue
                parts = row_str.split()
                try:
                    vals = [float(p) for p in parts]
                except ValueError:
                    i += 1
                    continue

                if len(vals) >= 10:
                    xb, yb, zb, area_b2, charge_e, atom_f = get_seg_cols(vals)
                    x_ang = xb * BOHR_TO_ANG
                    y_ang = yb * BOHR_TO_ANG
                    z_ang = zb * BOHR_TO_ANG
                    area_ang2 = area_b2 * BOHR2_TO_ANG2
                    sigma = (charge_e / area_ang2) if area_ang2 > 1e-12 else 0.0
                    segments.append((int(atom_f), x_ang, y_ang, z_ang, area_ang2, sigma))
                i += 1
            break
        i += 1

    if not atoms or not segments:
        raise ValueError(f"Failed to parse atoms ({len(atoms)}) or segments ({len(segments)}) from '{filepath}'.")

    return atoms, np.array(segments, dtype=float)


def get_bonds(atoms):
    """Identify covalent and Fe-Cp coordination bonds for 3D rendering."""
    bonds = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            el1, x1, y1, z1 = atoms[i]
            el2, x2, y2, z2 = atoms[j]
            dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
            cutoff = 2.35 if ("Fe" in (el1, el2)) else 1.65
            if dist < cutoff:
                bonds.append(((x1, x2), (y1, y2), (z1, z2)))
    return bonds
def render_3d_html(orcacosmo_file, atoms, segs):
    """Build and save an interactive ADF-style 3D sigma-surface HTML file."""
    adf_colorscale = [
        [0.0, "rgb(215, 25, 28)"],
        [0.35, "rgb(253, 174, 97)"],
        [0.5, "rgb(44, 162, 95)"],
        [0.65, "rgb(116, 173, 209)"],
        [1.0, "rgb(43, 131, 186)"],
    ]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=segs[:, 1], y=segs[:, 2], z=segs[:, 3],
        mode="markers",
        marker=dict(
            size=np.clip(segs[:, 4] * 18.0, 3.5, 9.5),
            color=segs[:, 5],
            colorscale=adf_colorscale,
            cmin=-0.015,
            cmax=0.015,
            opacity=0.68,
            colorbar=dict(title="σ (e/Å²)", thickness=16, x=1.02),
        ),
        text=[
            f"Atom {int(at)} ({atoms[int(at)][0]}) | σ = {sg:+.4f} e/Å² | Area = {ar:.3f} Å²"
            for at, _, _, _, ar, sg in segs
        ],
        hoverinfo="text",
        name="COSMO σ-Surface",
    ))

    atom_colors = {"Fe": "#d9480f", "C": "#495057", "H": "#f8f9fa"}
    atom_sizes = {"Fe": 14, "C": 8, "H": 5}
    for elem in ["Fe", "C", "H"]:
        sub = [(x, y, z) for (el, x, y, z) in atoms if el == elem]
        if sub:
            arr = np.array(sub)
            fig.add_trace(go.Scatter3d(
                x=arr[:, 0], y=arr[:, 1], z=arr[:, 2],
                mode="markers",
                marker=dict(size=atom_sizes[elem], color=atom_colors[elem], line=dict(width=1, color="black")),
                name=elem,
            ))

    bx, by, bz = [], [], []
    for (x1, x2), (y1, y2), (z1, z2) in get_bonds(atoms):
        bx.extend([x1, x2, None])
        by.extend([y1, y2, None])
        bz.extend([z1, z2, None])

    fig.add_trace(go.Scatter3d(
        x=bx, y=by, z=bz,
        mode="lines",
        line=dict(color="#343a40", width=4),
        hoverinfo="none",
        name="Bonds",
    ))

    fig.update_layout(
        title=f"ADF-Style COSMO Screening Charge Surface (σ) — {os.path.basename(orcacosmo_file)}",
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.8)"),
        scene=dict(aspectmode="data", xaxis_title="X (Å)", yaxis_title="Y (Å)", zaxis_title="Z (Å)"),
        margin=dict(l=0, r=40, b=0, t=45),
    )

    stem, _ = os.path.splitext(orcacosmo_file)
    out_html = f"{stem}_sigma_surface.html"
    fig.write_html(out_html)
    return out_html


def render_3d_static_eps(orcacosmo_file, atoms, segs):
    """Render and export publication-grade static 3D COSMO surface to .eps and .png."""
    adf_cmap = LinearSegmentedColormap.from_list(
        "adf_sigma",
        [
            (0.00, "#d7191c"),
            (0.35, "#fdae61"),
            (0.50, "#2ca25f"),
            (0.65, "#74add1"),
            (1.00, "#2b83ba"),
        ],
    )

    fig = plt.figure(figsize=(7.6, 6.2))
    ax = fig.add_subplot(111, projection="3d")

    for (x1, x2), (y1, y2), (z1, z2) in get_bonds(atoms):
        ax.plot([x1, x2], [y1, y2], [z1, z2], color="#343a40", lw=2.0, zorder=2)

    atom_styles = {
        "Fe": ("#d9480f", 160, "Fe"),
        "C": ("#495057", 55, "C"),
        "H": ("#f8f9fa", 28, "H"),
    }
    for elem, (color, size, label) in atom_styles.items():
        sub = [(x, y, z) for (el, x, y, z) in atoms if el == elem]
        if sub:
            arr = np.array(sub)
            ax.scatter(
                arr[:, 0], arr[:, 1], arr[:, 2],
                c=color, s=size, edgecolors="black", linewidths=0.8,
                depthshade=False, label=label, zorder=3
            )

    sc = ax.scatter(
        segs[:, 1], segs[:, 2], segs[:, 3],
        c=segs[:, 5], cmap=adf_cmap, vmin=-0.015, vmax=0.015,
        s=np.clip(segs[:, 4] * 32.0, 14.0, 52.0),
        alpha=0.52, edgecolors="none", depthshade=False,
        rasterized=True, zorder=4
    )

    coords = segs[:, 1:4]
    max_range = np.ptp(coords, axis=0).max() / 2.0
    mid = coords.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    ax.set_box_aspect([1.0, 1.0, 1.0])

    ax.view_init(elev=22, azim=38)
    ax.set_xlabel("X (Å)", fontsize=10, labelpad=6)
    ax.set_ylabel("Y (Å)", fontsize=10, labelpad=6)
    ax.set_zlabel("Z (Å)", fontsize=10, labelpad=6)
    ax.tick_params(labelsize=8.5)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.08, aspect=18)
    cbar.set_label(r"Screening Charge Density $\sigma$ ($e\,\mathrm{\AA}^{-2}$)", fontsize=10)
    cbar.ax.tick_params(labelsize=8.5)

    fid = extract_frame_id(orcacosmo_file)
    title_tag = f"Frame {fid}" if fid is not None else os.path.basename(orcacosmo_file)
    ax.set_title(f"COSMO Screening Charge Surface ({title_tag})", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    plt.tight_layout()
    out_stem = f"cosmo_surface_3d_frame{fid}" if fid is not None else os.path.splitext(orcacosmo_file)[0] + "_3d"
    out_eps = f"{out_stem}.eps"
    out_png = f"{out_stem}.png"
    plt.savefig(out_eps, format="eps", dpi=600, bbox_inches="tight")
    plt.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_eps, out_png
def extract_frame_id(filename):
    """Extract integer Frame_ID from filenames like 'cosmors_frame_1700.solute.orcacosmo'."""
    m = re.search(r"frame[_-]?(\d+)", os.path.basename(filename), re.IGNORECASE)
    if not m:
        m = re.search(r"(\d+)", os.path.basename(filename))
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    arg = itemgetter(1)(sys.argv) if len(sys.argv) > 1 else "--all"

    if arg == "--all":
        files = sorted(glob.glob("*.solute.orcacosmo"))
        if not files:
            raise FileNotFoundError("No .orcacosmo files found in current directory.")

        cavity_by_fid = {}
        for fp in files:
            fid = extract_frame_id(fp)
            if fid is None:
                continue
            atoms, segs = parse_orcacosmo(fp)
            fe_segs = segs[segs[:, 0] == 0]
            tot_area = float(np.sum(segs[:, 4]))
            fe_area = float(np.sum(fe_segs[:, 4])) if len(fe_segs) else 0.0
            fe_mean_sig = float(np.mean(fe_segs[:, 5])) if len(fe_segs) else 0.0

            cavity_by_fid[fid] = {
                "Frame_ID": fid,
                "COSMO_Total_Segments": len(segs),
                "COSMO_Total_Area_A2": round(tot_area, 4),
                "COSMO_Fe_Segments": len(fe_segs),
                "COSMO_Fe_Exposed_Area_A2": round(fe_area, 4),
                "COSMO_Fe_Mean_Sigma_e_A2": round(fe_mean_sig, 5),
            }
            if EXPORT_ALL_HTML:
                render_3d_html(fp, atoms, segs)

        areas = [v["COSMO_Total_Area_A2"] for v in cavity_by_fid.values()]
        fe_areas = [v["COSMO_Fe_Exposed_Area_A2"] for v in cavity_by_fid.values()]
        print(f"\n=== ALL-FRAMES .ORCACOSMO CAVITY SUMMARY ({len(cavity_by_fid)} frames) ===")
        print(f"Total COSMO Cavity Area : {np.mean(areas):.2f} ± {np.std(areas, ddof=1):.2f} Å² "
              f"(Range: {np.min(areas):.2f} – {np.max(areas):.2f} Å²)")
        print(f"Exposed Fe Cavity Area  : {np.mean(fe_areas):.2f} ± {np.std(fe_areas, ddof=1):.2f} Å² "
              f"(Range: {np.min(fe_areas):.2f} – {np.max(fe_areas):.2f} Å²)")

        if os.path.exists(SUMMARY_CSV):
            merged_rows = []
            with open(SUMMARY_CSV, "r", newline="") as f:
                for row in csv.DictReader(f):
                    fid = int(float(row["Frame_ID"]))
                    if fid in cavity_by_fid:
                        combined = dict(row)
                        for k, val in cavity_by_fid[fid].items():
                            if k != "Frame_ID":
                                combined[k] = val
                        merged_rows.append(combined)

            if merged_rows:
                with open(MERGED_OUT_CSV, "w", newline="") as f:
                    first_row = itemgetter(0)(merged_rows)
                    writer = csv.DictWriter(f, fieldnames=list(first_row.keys()))
                    writer.writeheader()
                    writer.writerows(merged_rows)
                print(f"Merged {len(merged_rows)} frames -> saved '{MERGED_OUT_CSV}'.")

                print("\n=== CORRELATIONS WITH COSMO CAVITY & EXPOSED Fe AREA ===")
                tot_a = np.array([float(r["COSMO_Total_Area_A2"]) for r in merged_rows])
                fe_a = np.array([float(r["COSMO_Fe_Exposed_Area_A2"]) for r in merged_rows])
                for col in ["Fe_VDD_Charge", "Avg_HCp_VDD_Charge", "Orig_ln_comb", "New_ln_comb", "New_ln_disp", "New_Conc_M"]:
                    y = np.array([float(r[col]) for r in merged_rows])
                    rt, pt = pearsonr(tot_a, y)
                    rf, pf = pearsonr(fe_a, y)
                    print(f"  {col:<22} | vs. Total Area: r = {rt:+.3f} (p={pt:.1e}) | vs. Fe Area: r = {rf:+.3f} (p={pf:.1e})")
    else:
        atoms, segs = parse_orcacosmo(arg)
        fe_segs = segs[segs[:, 0] == 0]
        out_html = render_3d_html(arg, atoms, segs)
        out_eps, out_png = render_3d_static_eps(arg, atoms, segs)
        print(f"Parsed '{arg}': {len(atoms)} atoms, {len(segs)} surface segments.")
        print(f"Total COSMO Cavity Area : {np.sum(segs[:, 4]):.2f} Å²")
        print(f"Exposed Fe Segments     : {len(fe_segs)} (Area = {np.sum(fe_segs[:, 4]):.2f} Å², "
              f"Mean σ = {np.mean(fe_segs[:, 5]):+.4f} e/Å²)")
        print(f"Saved 3D HTML viewer    : '{out_html}'")
        print(f"Saved static 3D plots   : '{out_eps}' and '{out_png}'")

