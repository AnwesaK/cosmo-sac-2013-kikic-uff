import os
import sys
import matplotlib.pyplot as plt
import numpy as np

ATOMIC_MASSES = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "FE": 55.845,
}


def read_xyz_trajectory(file_path):
  """Auto-detects atom count from line 1 and reads coordinates + atomic masses."""
  if not os.path.exists(file_path):
    print(f"Error: File '{file_path}' not found.")
    sys.exit(1)

  print(f"Reading trajectory from {file_path}...")
  frames = []
  masses = None
  expected_atoms = None

  with open(file_path, "r") as f:
    while True:
      line = f.readline()
      if not line:
        break
      line_s = line.strip()
      if not line_s:
        continue
      try:
        natoms = int(line_s)
      except ValueError:
        continue

      if expected_atoms is None:
        expected_atoms = natoms

      f.readline()  # Skip energy/comment line

      frame_coords = []
      frame_masses = []
      for _ in range(natoms):
        atom_line = f.readline().split()
        if len(atom_line) >= 4:
          el_str, x_str, y_str, z_str, *_ = atom_line
          frame_masses.append(ATOMIC_MASSES.get(el_str.upper(), 12.011))
          frame_coords.append([float(x_str), float(y_str), float(z_str)])

      if len(frame_coords) == expected_atoms:
        frames.append(frame_coords)
        if masses is None:
          masses = np.array(frame_masses, dtype=float)

  frames = np.array(frames, dtype=float)
  print(
      f"Successfully loaded {len(frames)} frames ({expected_atoms} atoms/frame)."
  )
  return frames, masses


def remove_mass_weighted_kabsch_drift(coords, masses, solvent_slice):
  """
    Removes rigid-body translation and rotation using mass-weighted Kabsch
    alignment anchored on the solvent framework.
    """
  print("Applying mass-weighted Kabsch alignment (translation + rotation)...")
  aligned_coords = np.zeros_like(coords)
  solv_masses = masses[solvent_slice]
  M_solv = np.sum(solv_masses)

  ref_solv = coords[0, solvent_slice, :]
  ref_com = np.sum(ref_solv * solv_masses[:, None], axis=0) / M_solv
  ref_solv_centered = ref_solv - ref_com

  for f in range(len(coords)):
    curr_all = coords[f, :, :]
    curr_solv = curr_all[solvent_slice, :]

    curr_com = np.sum(curr_solv * solv_masses[:, None], axis=0) / M_solv
    curr_all_centered = curr_all - curr_com
    curr_solv_centered = curr_all_centered[solvent_slice, :]

    # Mass-weighted covariance matrix H
    H = np.dot((curr_solv_centered * solv_masses[:, None]).T, ref_solv_centered)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(U, Vt)

    if np.linalg.det(R) < 0:
      Vt[2, :] *= -1
      R = np.dot(U, Vt)

    aligned_coords[f, :, :] = np.dot(curr_all_centered, R)

  print("Mass-weighted Kabsch alignment completed.")
  return aligned_coords


def calculate_msd_and_diffusion(
    rel_pos_block, dt, block_id, mass_factor, prefix
):
  """Calculates MSD, fits the linear region, and applies the reduced-mass correction."""
  n_frames = len(rel_pos_block)
  max_tau = n_frames // 2
  msd = np.zeros(max_tau)
  time_axis = np.arange(max_tau) * dt

  for tau in range(1, max_tau):
    diffs = rel_pos_block[tau:] - rel_pos_block[:-tau]
    sq_dist = np.sum(diffs**2, axis=1)
    msd[tau] = np.mean(sq_dist) * mass_factor

  fit_end = int(max_tau * 0.15)
  if fit_end < 5:
    fit_end = min(5, max_tau)

  x_fit = time_axis[:fit_end]
  y_fit = msd[:fit_end]

  slope, intercept = np.polyfit(x_fit, y_fit, 1)
  y_pred = slope * x_fit + intercept
  ss_res = np.sum((y_fit - y_pred) ** 2)
  ss_tot = np.sum((y_fit - np.mean(y_fit)) ** 2)
  r_squared = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

  D_msd = slope / 6.0  # Å^2/ps
  return time_axis, msd, D_msd, r_squared, fit_end, slope, intercept

def export_droplet_radius_evolution(coords, masses, dt, out_txt="droplet_radius_evolution.txt"):
  """
    Computes the instantaneous mass-weighted root-mean-square droplet radius
    R_rms(t) and effective outer radius R_eff(t) = sqrt(5/3) * R_g(t) across all
    frames and writes 'droplet_radius_evolution.txt' for FFT breathing analysis.
    """
  total_mass = np.sum(masses)
  n_frames = len(coords)
  times = np.arange(n_frames) * dt

  # Instantaneous center of mass of the entire nanodroplet
  com = np.einsum("fia,i->fa", coords, masses) / total_mass
  rel_coords = coords - com[:, None, :]

  # Mass-weighted radius of gyration R_g(t) and equivalent solid-sphere radius R_eff(t)
  sq_dist = np.sum(rel_coords**2, axis=2)
  rg = np.sqrt(np.sum(sq_dist * masses[None, :], axis=1) / total_mass)
  r_eff = np.sqrt(5.0 / 3.0) * rg

  with open(out_txt, "w") as f:
    f.write("# Time_ps    R_eff_Angstrom    R_gyr_Angstrom\n")
    for t_val, re_val, rg_val in zip(times, r_eff, rg):
      f.write(f"{t_val:10.5f}    {re_val:14.6f}    {rg_val:14.6f}\n")

  print(f"Saved droplet radius evolution ({n_frames} frames) to: '{out_txt}'")

def analyze_diffusion(file_path):
  total_time_ps = 20.0
  equilibration_time_ps = 6.0
  n_blocks = 7

  raw_coords, masses = read_xyz_trajectory(file_path)
  n_frames, total_atoms, _ = raw_coords.shape
  n_solv_mol = (total_atoms - 21) // 6
  cluster_label = f"{1 + n_solv_mol}"

  solute_slice = slice(0, 21)
  solvent_slice = slice(21, total_atoms)

  coords = remove_mass_weighted_kabsch_drift(raw_coords, masses, solvent_slice)

  dt = total_time_ps / n_frames
  export_droplet_radius_evolution(coords, masses, dt, out_txt="droplet_radius_evolution.txt")
  equiv_frames = int(equilibration_time_ps / dt)
  prod_coords = coords[equiv_frames:]
  n_prod_frames = len(prod_coords)

  solute_masses = masses[solute_slice]
  solvent_masses = masses[solvent_slice]
  M_sol = np.sum(solute_masses)
  M_solv = np.sum(solvent_masses)
  mass_factor = M_solv / (M_sol + M_solv)

  solute_com = (
      np.einsum("fia,i->fa", prod_coords[:, solute_slice, :], solute_masses)
      / M_sol
  )
  solvent_com = (
      np.einsum("fia,i->fa", prod_coords[:, solvent_slice, :], solvent_masses)
      / M_solv
  )
  rel_pos = solute_com - solvent_com

  block_size = n_prod_frames // n_blocks
  block_D_values, block_R2_values = [], []

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
  cmap = plt.get_cmap("viridis")
  colors = [cmap(i) for i in np.linspace(0, 0.8, n_blocks)]

  for b in range(n_blocks):
    start_f = b * block_size
    end_f = start_f + block_size
    block_rel_pos = rel_pos[start_f:end_f]

    t_axis, msd_curve, D_val, r2_val, f_end, slope, intercept = (
        calculate_msd_and_diffusion(
            block_rel_pos, dt, b + 1, mass_factor, cluster_label
        )
    )
    block_D_values.append(D_val)
    block_R2_values.append(r2_val)

    ax1.plot(
        t_axis, msd_curve, label=f"Block {b+1} MSD", color=colors[b], lw=1.5
    )
    ax1.plot(
        t_axis[:f_end],
        slope * t_axis[:f_end] + intercept,
        color=colors[b],
        linestyle="--",
        alpha=0.7,
        label=f"B{b+1} Fit (R²={r2_val:.2f})",
    )

  # Green-Kubo VACF
  rel_vel = (rel_pos[1:] - rel_pos[:-1]) / dt
  max_tau_vacf = len(rel_vel) // 2
  vacf = np.zeros(max_tau_vacf)
  time_axis_vacf = np.arange(max_tau_vacf) * dt

  for tau in range(max_tau_vacf):
    dots = np.sum(
        (rel_vel[tau:] if tau > 0 else rel_vel)
        * (rel_vel[:-tau] if tau > 0 else rel_vel),
        axis=1,
    )
    vacf[tau] = np.mean(dots) * mass_factor

  zero_crossings = np.flatnonzero(vacf < 0)
  cut_off_idx = (
      int(zero_crossings.item(0)) if zero_crossings.size > 0 else len(vacf) // 10
  )
  D_vacf = (1.0 / 3.0) * np.trapezoid(
      vacf[:cut_off_idx], time_axis_vacf[:cut_off_idx]
  )

  mean_D_msd = np.mean(block_D_values)
  std_D_msd = np.std(block_D_values)

  print("\n" + "=" * 64)
  print(f" FULL CORRECTED (MASS-WEIGHTED KABSCH + COM + REDUCED MASS) N={cluster_label}")
  print("=" * 64)
  for i in range(n_blocks):
    print(
        f"Block {i+1}: D = {block_D_values[i]:.6f} Å²/ps  (R² ="
        f" {block_R2_values[i]:.4f})"
    )
  print("-" * 64)
  print(f"Einstein MSD Average : {mean_D_msd * 1e-8:.6e} ± {std_D_msd * 1e-8:.6e} m²/s")
  print(f"Green-Kubo VACF      : {D_vacf * 1e-8:.6e} m²/s (cutoff: {time_axis_vacf[cut_off_idx]:.3f} ps)")
  print("=" * 64 + "\n")

  ax1.set_title(f"Full-Corrected Confined MSD (N = {cluster_label}, 7 Blocks)")
  ax1.set_xlabel("Time Correlation Lag (ps)")
  ax1.set_ylabel("MSD (Å²)")
  ax1.grid(True, alpha=0.3)
  ax1.legend(fontsize="x-small", loc="upper left", ncol=2)

  ax2.plot(time_axis_vacf, vacf, color="navy", lw=2, label="Relative VACF")
  ax2.axhline(0, color="black", linestyle=":", alpha=0.5)
  ax2.set_title(f"Velocity Autocorrelation Function (N = {cluster_label})")
  ax2.set_xlabel("Time Correlation Lag (ps)")
  ax2.set_ylabel("VACF (Å²/ps²)")
  ax2.grid(True, alpha=0.3)
  ax2.legend()

  plt.tight_layout()
  output_png = f"full_corrected_7block_plot_{cluster_label}.png"
  output_eps = f"full_corrected_7block_plot_{cluster_label}.eps"
  plt.savefig(output_png, dpi=300, bbox_inches="tight")
  plt.savefig(output_eps, format="eps", dpi=600, bbox_inches="tight")
  plt.close(fig)
  print(f"Saved plots to: '{output_png}' and '{output_eps}'")


if __name__ == "__main__":
  if len(sys.argv) < 2:
    print("Usage: python3.15 droplet_diffusion_full_corrected.py <trajectory.xyz>")
    sys.exit(1)
  _, traj_arg, *_ = sys.argv
  analyze_diffusion(traj_arg)

